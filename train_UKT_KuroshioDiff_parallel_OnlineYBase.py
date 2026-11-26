# -*- coding: utf-8 -*-
"""
train_UKT_KuroshioDiff_parallel.py
"""

import os
import sys
import time
import argparse
import random
import copy
import hashlib
import json
from datetime import datetime
import subprocess
import tempfile
sys.path.append(
    os.path.abspath(os.path.join(os.path.abspath(__file__), "..", "..", "..", ".."))
)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import DATA_01_DIRECTORY, get_path

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import scipy.io
import numpy as np

import UKT_KuroshioDiff_model as uktdiff_model


# 统一模型版本管理
MODEL_VERSION = "RFV_Vonly_joint_S3"
MODEL_FULL_NAME = f"{MODEL_VERSION}_VResidual_ConditionalDiffusion"
DEFAULT_RUN_NAME = MODEL_VERSION

# S2联合优化训练设计标识，用于Resume配置兼容检查。
# 与S1的梯度更新规则不同，不允许直接恢复S1的优化器训练状态。
RESUME_TRAINING_DESIGN_ID = "RFV_Vonly_joint_S2_DiffCastWeightedJoint_v1"

# =============================================================================
# V31: UKT Flow label assembly configuration
# =============================================================================

# None表示使用原始Split的全部输入样本。
#
# train_sample_ids:
#     默认Train2021。
#
# valid_sample_ids:
#     默认Valid123。
#
# flow_label_overrides:
#     {输入sample_id: Flow标签sample_id}
#
# allow_oracle_leakage:
#     正式预报必须False。
#     仅非标准研究实验可以True。
#
# Flow标签库始终包含原始Train/Valid/Test全部样本。
# 该配置只改变正式训练和验证使用的样本及标签映射，
# 不修改已经缓存的原始Flow真值。

# FLOW_LABEL_ASSEMBLY_CONFIG = {
#     "train_sample_ids": None,
#     "valid_sample_ids": None,
#     "flow_label_overrides": {},
#     "allow_oracle_leakage": False,
# }


# FLOW_LABEL_ASSEMBLY_CONFIG = {
#     "train_sample_ids": None,
#     "valid_sample_ids": None,

#     # 使用全部415个Test Flow标签，
#     # 替换Train前415个样本的Flow标签。
#     #
#     # Train sample_id: 0 ~ 414
#     # Test  sample_id: 2190 ~ 2604
#     "flow_label_overrides": {
#         train_sid: test_sid
#         for train_sid, test_sid in zip(
#             range(0, 415),
#             range(2190, 2605),
#         )
#     },
#     # 非标准标签映射，必须显式开启
#     "allow_oracle_leakage": True,
# }


FLOW_LABEL_ASSEMBLY_CONFIG = {
    "train_sample_ids": None,
    "valid_sample_ids": None,
    "flow_label_overrides": {},
    "allow_oracle_leakage": False,
}

def _v31_inline_assembly_hash():
    encoded = json.dumps(
        FLOW_LABEL_ASSEMBLY_CONFIG,
        sort_keys=True,
        ensure_ascii=False,
        default=list,
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


# =============================================================================
# 1. Arguments
# =============================================================================

def str2bool(x):
    return str(x).lower() in ["true", "1", "yes", "y"]


parser = argparse.ArgumentParser(
    description="V-only conditional diffusion training"
)
parser.add_argument("--distributed", type=str, default="auto")
parser.add_argument(
    "--execution_mode", type=str, default="train",
    choices=["train", "initial_direct_flow_cache"],
)
parser.add_argument("--initial_direct_flow_cache_dir", type=str, default="")
parser.add_argument("--direct_flow_cache_batch_size", type=int, default=2)
parser.add_argument("--test_mode", type=str, default="false")
parser.add_argument("--use_amp", type=str, default="true")
parser.add_argument("--make_save_dir", type=str, default="true")
# resume / checkpoint recovery
parser.add_argument("--resume", type=str, default="false", help="是否从 checkpoint 恢复训练。")
parser.add_argument("--resume_ckpt", type=str, default="", help="用于恢复训练的 checkpoint 路径，通常是 latest.pt。")
parser.add_argument("--resume_extra_epochs", type=int, default=0, help="resume 后额外继续训练多少个 epoch。0 表示使用 --epoch_num 作为最终总 epoch。")
parser.add_argument("--resume_save_dir", type=str, default="", help="resume 后继续写入的保存目录。为空时默认使用 resume_ckpt 所在目录。")
parser.add_argument("--resume_strict_load", type=str, default="true", help="加载 model_state_dict 时是否 strict=True。")
parser.add_argument("--resume_load_optimizer", type=str, default="true", help="resume 时是否恢复 optimizer_state_dict。")
parser.add_argument("--resume_load_scaler", type=str, default="true", help="resume 时是否恢复 AMP GradScaler 状态。")
parser.add_argument("--resume_load_scheduler", type=str, default="true", help="resume 时是否恢复学习率调度器状态。")
parser.add_argument("--resume_restore_rng", type=str, default="true", help="resume 时是否恢复 Python/Numpy/Torch/CUDA RNG 状态。")
parser.add_argument("--resume_check_config", type=str, default="true", help="resume 时是否检查当前关键配置与 checkpoint 配置一致。")
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument(
    "--flow_stats_batch_size",
    type=int,
    default=2,
    help=(
        "训练开始前计算逐lead UKT delta-flow训练集统计量时，"
        "每个rank单独使用的batch size。"
        "只影响Flow统计阶段，不影响正式训练batch size。"
    ),
)
parser.add_argument("--epoch_num", type=int, default=300)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--num_workers", type=int, default=2)
parser.add_argument("--grad_clip", type=float, default=0.0)
parser.add_argument(
    "--ema_decay",
    type=float,
    required=True,
    help=(
        "EMA参数平滑系数，范围(0,1)。"
        "训练始终使用raw model；EMA只用于候选权重保存和"
        "离线validation ensemble比较。"
    ),
)

parser.add_argument(
    "--experiment_seed",
    type=int,
    required=True,
    help=(
        "用于固定模型初始化以及各rank训练随机过程的基础seed。"
    ),
)

parser.add_argument(
    "--cudnn_benchmark",
    type=str,
    default="false",
    help=(
        "严格消融实验建议false，避免cuDNN benchmark在不同运行中"
        "因benchmark噪声选择不同卷积算法。"
    ),
)

parser.add_argument(
    "--cudnn_deterministic",
    type=str,
    default="true",
    help=(
        "严格消融实验建议true，使cuDNN优先使用确定性卷积算法。"
    ),
)

parser.add_argument(
    "--deterministic_algorithms",
    type=str,
    default="false",
    help=(
        "是否启用torch.use_deterministic_algorithms。"
        "默认false，避免当前CUDA算子不存在确定性实现时直接报错；"
        "确认当前环境全部支持后可设true进行更严格复现实验。"
    ),
)

parser.add_argument(
    "--lr_scheduler",
    type=str,
    default="multistep",
    choices=["none", "multistep"],
    help=(
        "学习率调度方式。none表示固定学习率；"
        "multistep表示在指定epoch后按gamma分段衰减。"
    ),
)
parser.add_argument(
    "--lr_milestones",
    type=str,
    default="30,50,75",
    help=(
        "MultiStepLR的epoch节点，使用英文逗号分隔，"
        "例如30,50,75。"
    ),
)
parser.add_argument(
    "--lr_gamma",
    type=float,
    default=0.5,
    help="MultiStepLR每次衰减的乘数。",
)
parser.add_argument(
    "--candidate_save_epochs",
    type=str,
    required=True,
    help=(
        "额外保存candidate checkpoint的epoch列表，"
        "使用英文逗号分隔，例如"
        "5,10,15,20,25,30,40,50,60。"
        "最终epoch无论是否在列表中都会额外保存。"
    ),
)
parser.add_argument(
    "--train_sampler_mode",
    type=str,
    default="block_shuffle_distributed",
    choices=[
        "block_shuffle_distributed",
        "random_distributed",
    ],
    help=(
        "训练集采样策略。"
        "block_shuffle_distributed表示分布式块级随机采样；"
        "random_distributed表示经典DistributedSampler纯随机采样。"
    ),
)
parser.add_argument(
    "--train_block_size",
    type=int,
    default=8,
    help=(
        "分布式块级随机采样的块大小。"
        "仅在train_sampler_mode="
        "block_shuffle_distributed时生效。"
    ),
)
parser.add_argument(
    "--train_sampler_seed",
    type=int,
    default=20260716,
    help=(
        "两种训练Sampler共同使用的基础随机种子。"
        "实际每个epoch均通过set_epoch改变采样顺序。"
    ),
)
parser.add_argument(
    "--fixed_valid_diffusion",
    type=str,
    default="true",
    help=(
        "验证阶段是否按sample_id固定扩散步t和noise。"
        "true时，同一样本跨epoch、batch size、rank划分"
        "始终使用相同t和noise。"
    ),
)
parser.add_argument(
    "--valid_t_seed",
    type=int,
    default=20260718,
    help=(
        "固定验证t分配的随机种子。"
        "验证集t先分层覆盖0到diffusion_steps-1，"
        "再用该种子打乱并绑定到sample_id。"
    ),
)
parser.add_argument(
    "--valid_noise_seed",
    type=int,
    default=20260719,
    help=(
        "固定验证noise的基础随机种子。"
        "每个样本的实际seed由该值和sample_id唯一确定。"
    ),
)

parser.add_argument(
    "--train_t_sampling_mode",
    type=str,
    default="uniform",
    choices=[
        "uniform",
    ],
    help=(
        "RFV_Vonly_21训练固定使用全范围均匀timestep采样。"
        "不再使用high_noise_mixture额外高噪声强化。"
    ),
)

# parser.add_argument("--input_len", type=int, default=12)
# parser.add_argument("--output_len", type=int, default=12)
# parser.add_argument("--valid_raw_steps", type=int, default=146)
# parser.add_argument("--test_raw_steps", type=int, default=438)

parser.add_argument("--input_len", type=int, default=12)
parser.add_argument("--output_len", type=int, default=12)
parser.add_argument("--valid_raw_steps", type=int, default=336)
parser.add_argument("--test_raw_steps", type=int, default=248)


parser.add_argument(
    "--rfv1_dataset_dir",
    type=str,
    required=True,
    help=(
        "RFV数据集根目录。"
        "主要用于定位默认的rfv1_residual_stats.pt。"
    ),
)

parser.add_argument(
    "--residual_stats_path",
    type=str,
    default="",
    help=(
        "可选。为空时使用"
        "rfv1_dataset_dir/rfv1_residual_stats.pt。"
    ),
)
parser.add_argument(
    "--x_hist_frames_path",
    type=str,
    required=True,
    help=(
        "完整归一化SODA时间序列x_hist_frames.npy。"
        "形状应为[N_time,157,61,105]。"
    ),
)
parser.add_argument(
    "--x_hist_frames_start_idx",
    type=int,
    default=0,
    help=(
        "x_hist_frames.npy第0帧对应的"
        "全局SODA时间索引。"
    ),
)
parser.add_argument(
    "--ukt_state_dict_path",
    type=str,
    required=True,
    help=(
        "冻结旧UKT的state_dict路径。"
        "训练时每个rank在本地GPU在线生成y_base。"
    ),
)
parser.add_argument(
    "--old_ukt_strict_load",
    type=str,
    default="true",
    help=(
        "加载旧UKT权重时是否要求missing_keys和"
        "unexpected_keys均为空。"
    ),
)
parser.add_argument(
    "--old_ukt_use_amp",
    type=str,
    default="false",
    help="旧UKT参与训练时是否使用AMP。首次联合实验建议false。",
)
parser.add_argument("--old_ukt_lr", type=float, default=1e-5)
parser.add_argument("--old_ukt_clip_value", type=float, default=10.0)
parser.add_argument(
    "--old_ukt_flow_lead_weights",
    type=str,
    default=",".join(["1.0"] * 12),
    help="Direct Flow12监督的12个逐Lead正权重；训练时自动归一化为平均值1，与扩散Flow权重独立。",
)
parser.add_argument(
    "--lambda_old_flow12", type=float, default=1.0,
    help="V34 Direct未来12 Lead UKT Flow SmoothL1的权重。",
)
parser.add_argument(
    "--lambda_old_v12",
    type=float,
    default=0.0,
    help="未来12帧Masked V-MSE辅助监督权重，0表示关闭。",
)
parser.add_argument(
    "--old_v12_reference_override",
    type=float,
    default=0.0,
    help="已预计算的原始Direct Train V12 Masked MSE；正值直接使用，0重新扫描Train2021。",
)
parser.add_argument(
    "--joint_alpha",
    type=float,
    default=0.5,
    help=(
        "DiffCast式联合Loss权重，范围[0,1]。"
        "Joint=(1-alpha)*Direct+alpha*Diffusion。"
        "支持0、0.5、1及区间内其他权重。"
    ),
)
parser.add_argument(
    "--joint_grad_mode",
    type=str,
    default="standard",
    choices=["standard", "weak", "isolated"],
    help=(
        "standard: S2标准加权联合反向传播，不执行弱反馈梯度重组；"
        "weak: 保留S1的弱反馈比例限制与梯度重组；"
        "isolated: Diffusion条件输入与Direct梯度隔离。"
    ),
)
parser.add_argument(
    "--weak_feedback_max_ratio",
    type=float,
    default=0.01,
    help=(
        "仅joint_grad_mode=weak时生效。"
        "限制扩散反馈在rnn2上的梯度范数相对于"
        "Direct独立监督梯度范数的最大比例。"
        "允许设置任意有限非负值。"
        "0表示不保留扩散反馈梯度。"
        "standard和isolated模式不使用此参数。"
    ),
)
parser.add_argument(
    "--lambda_ddim_center", type=float, default=0.0,
    help="完整DDIM实际UKT集合中心不对称Loss权重；0关闭。",
)
parser.add_argument(
    "--ddim_center_negative_weight", type=float, default=1.0,
    help="中心负向UKT订正的平方惩罚系数，建议通过训练命令设置为大于1。",
)
parser.add_argument(
    "--ddim_center_positive_tolerance_sv", type=float, default=0.0,
    help="中心正向UKT订正的免惩罚容忍区间上限，单位Sv；0表示无容忍区间。",
)
parser.add_argument(
    "--ddim_center_every", type=int, default=4,
    help="每隔多少个训练batch执行一次完整DDIM的UKT约束。",
)
parser.add_argument(
    "--ddim_center_members", type=int, default=8,
    help="同一预报条件的独立完整DDIM成员数；V35默认M8。",
)
parser.add_argument(
    "--ddim_center_steps", type=int, default=10,
    help="完整DDIM采样步数，固定eta=0。",
)
parser.add_argument(
    "--ddim_center_grad_steps", type=int, default=2,
    help="末尾参与反传的DDIM步数，前面的步骤无梯度。",
)
parser.add_argument(
    "--lambda_ddim_amplitude", type=float, default=0.0,
    help="V35完整DDIM单成员UKT超额订正幅度Loss权重；0关闭。",
)
parser.add_argument(
    "--ddim_amplitude_quantile", type=float, default=0.90,
    help="Train2021初始Direct真实UKT残差绝对值逐Lead分位数，建议0.90或0.95。",
)
parser.add_argument("--enable_joint_gradient_audit", type=str, default="false")
parser.add_argument("--joint_gradient_audit_every", type=int, default=5)
parser.add_argument("--joint_gradient_audit_param_tensors", type=int, default=4)



parser.add_argument("--diffusion_steps", type=int, default=1000)
parser.add_argument("--base_channels", type=int, default=32)
parser.add_argument("--time_dim", type=int, default=256)
parser.add_argument(
    "--prediction_type",
    type=str,
    default="v",
    choices=["v"],
)
parser.add_argument("--beta_schedule", type=str, default="linear", choices=["linear", "cosine"])
parser.add_argument("--beta_start", type=float, default=1e-4)
parser.add_argument("--beta_end", type=float, default=2e-2)
parser.add_argument(
    "--rescale_betas_zero_snr",
    type=str,
    default="true",
    help=(
        "是否把现有beta schedule重标定为zero-terminal-SNR。"
        "RFV_Vonly_21正式训练保持true。"
    ),
)
parser.add_argument("--groups", type=int, default=8)
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--use_mid_attention", type=str, default="true")
parser.add_argument("--use_temporal_mid_attention", type=str, default="true")
parser.add_argument("--out_init_std", type=float, default=1e-4)

parser.add_argument(
    "--corrector_condition_channels",
    type=int,
    default=48,
)

parser.add_argument(
    "--corrector_spatial_channels",
    type=str,
    default="64,96,128",
)

parser.add_argument(
    "--corrector_tcn_layers",
    type=int,
    default=3,
)

parser.add_argument(
    "--corrector_use_ukt_condition",
    type=str,
    default="true",
)

parser.add_argument(
    "--enable_corrector",
    type=str,
    default="false",
    help=(
        "是否启用Corrector。"
        "RFV29默认false，训练、验证和Selftest均不使用Corrector。"
        "Corrector模块及代码仍然保留。"
    ),
)

parser.add_argument(
    "--lambda_corrector_v",
    type=float,
    required=True,
)

parser.add_argument(
    "--lambda_corrector_flow",
    type=float,
    required=True,
)

parser.add_argument(
    "--lambda_v_denoise",
    type=float,
    required=True,
    help="39通道V残差P2-style weighted去噪损失权重；x0模式直接监督标准化残差。",
)

parser.add_argument(
    "--lambda_v_structure",
    type=float,
    required=True,
    help=(
        "V23 multi-scale signed physical V-residual structure loss总权重。"
        "直接监督预测physical V residual与真实physical V residual，"
        "不做clip/clamp/post-hoc rescale；设为0可用于structure消融。"
    ),
)

parser.add_argument(
    "--structure_scale_weights",
    type=str,
    required=True,
    help=(
        "V23 multi-scale structure loss三个空间尺度的相对权重，"
        "依次对应原始分辨率、2x2 pooling、4x4 pooling。"
        "使用英文逗号分隔，要求3个值均>=0且总和为1。"
        "例如0.5,0.3,0.2。"
    ),
)

parser.add_argument(
    "--structure_ukt_region_boost",
    type=float,
    required=True,
    help=(
        "V23 structure loss对UKT transport直接使用区域的附加权重。"
        "0表示全ocean完全等权；0.5表示该区域权重为普通ocean的1.5倍。"
        "这里只进行loss weighting，不改变预测场或生成residual。"
    ),
)

parser.add_argument(
    "--lambda_flow",
    type=float,
    required=True,
    help=(
        "signed lead-wise UKT transport辅助损失的基础权重。"
        "实际训练权重还会乘以timestep reliability和epoch annealing。"
        "允许设为0，用于纯diffusion对照实验。"
    ),
)

parser.add_argument(
    "--flow_high_noise_start_t",
    type=int,
    required=True,
    help=(
        "Flow辅助开始从完整权重1.0向高噪声floor衰减的timestep。"
        "该timestep及以下保持完整Flow监督。"
    ),
)

parser.add_argument(
    "--flow_high_noise_end_t",
    type=int,
    required=True,
    help=(
        "Flow辅助完成high-noise timestep annealing的timestep。"
        "该timestep及以上固定为flow_high_noise_min_weight。"
    ),
)

parser.add_argument(
    "--flow_high_noise_min_weight",
    type=float,
    required=True,
    help=(
        "Flow辅助在high-noise end_t及以上保留的最小相对权重，"
        "范围[0,1]。V21 main experiment建议使用弱非零值；"
        "设为0可复现V20的high-noise完全关闭策略。"
    ),
)

parser.add_argument(
    "--flow_epoch_anneal_start_epoch",
    type=int,
    required=True,
    help=(
        "Flow辅助开始进行epoch-wise annealing的epoch。"
        "该epoch及以前保持基础权重。"
    ),
)

parser.add_argument(
    "--flow_epoch_anneal_end_epoch",
    type=int,
    required=True,
    help=(
        "Flow辅助完成epoch-wise annealing的epoch。"
        "该epoch及以后固定为flow_epoch_min_weight。"
    ),
)

parser.add_argument(
    "--flow_epoch_min_weight",
    type=float,
    required=True,
    help=(
        "Flow辅助在epoch annealing结束后的最小相对权重，"
        "范围[0,1]。V21 main experiment应设置为弱非零值，"
        "使后期保留UKT anchor；0仅用于纯diffusion消融。"
    ),
)

parser.add_argument(
    "--flow_label_cache_path",
    type=str, default="",
    help="V32仅兼容旧参数，不再读取任何Flow监督缓存。",
)

parser.add_argument(
    "--flow_label_cache_mode",
    type=str, default="off",
    choices=["off"],
    help="V32必须关闭旧Flow缓存与Oracle映射。",
)
# V31 Flow标签拼装统一由文件顶部的
# FLOW_LABEL_ASSEMBLY_CONFIG控制。
# 不再使用外部JSON或命令行Leakage开关。

parser.add_argument(
    "--enable_flow_gradient_audit",
    type=str,
    default="false",
    help="仅在训练阶段完整日志Batch上测量两项Loss对x0预测的梯度。",
)

parser.add_argument(
    "--flow_lead_weights",
    type=str,
    required=True,
    help=(
        "12个forecast lead的UKT transport auxiliary相对权重，"
        "使用英文逗号分隔，例如"
        "0.9,0.9,0.9,0.9,1.0,1.0,1.0,1.0,1.1,1.1,1.1,1.1。"
        "只作用于transport auxiliary，不作用于V-denoise。"
        "为避免改变Flow总强度，12个权重的平均值必须为1。"
    ),
)

parser.add_argument(
    "--enable_flow_distribution_audit",
    type=str,
    default="false",
    help=(
        "是否在训练开始前额外统计valid的UKT delta-flow分布。"
        "train统计始终计算，因为Flow loss需要逐lead训练集std；"
        "test set在训练脚本中不读取，避免任何提前查看test分布。"
    ),
)

parser.add_argument(
    "--p2_gamma",
    type=float,
    required=True,
    help=(
        "P2-style timestep weighting的gamma。"
        "实际权重为1/(k+SNR(t))^gamma。"
    ),
)

parser.add_argument(
    "--p2_k",
    type=float,
    required=True,
    help=(
        "P2-style timestep weighting的k，必须>0。"
    ),
)

parser.add_argument(
    "--lambda_energy",
    type=float,
    default=0.0,
    help="超额UKT订正能量Loss权重，0表示关闭。",
)
parser.add_argument(
    "--energy_quantile",
    type=float,
    default=0.95,
    help="使用原始old UKT的Train真实UKT残差绝对值分位数。",
)
parser.add_argument(
    "--energy_max_t",
    type=int,
    default=700,
    help="仅对t不大于该阈值的样本施加超额能量约束。",
)



parser.add_argument(
    "--code_version",
    type=str,
    default=DEFAULT_RUN_NAME,
    help="本次实验名称，仅用于结果目录与记录，不代表模型版本。",
)

parser.add_argument("--enable_epoch_selftest", type=str, default="true")
parser.add_argument("--selftest_every", type=int, default=5)
parser.add_argument("--selftest_start_epoch", type=int, default=3)
parser.add_argument(
    "--selftest_split",
    type=str,
    default="test",
    choices=["train", "valid", "test"],
    help="Selftest数据集，默认test；仅用于诊断，不参与正式Valid选模。",
)
parser.add_argument(
    "--selftest_num_samples",
    type=int,
    default=16,
    help=(
        "固定DDIM采样sanity-check使用的验证样本数。"
        "该小规模selftest不再承担正式ensemble结论。"
    ),
)
parser.add_argument("--selftest_batch_size", type=int, default=2)
parser.add_argument("--selftest_num_members", type=int, default=6)
parser.add_argument("--selftest_sample_steps", type=int, default=50)
parser.add_argument("--selftest_sampler", type=str, default="ddim", choices=["ddim", "ddpm"])
parser.add_argument("--selftest_eta", type=float, default=0.0)
parser.add_argument("--selftest_noise_seed", type=int, default=20260707)

parser.add_argument(
    "--selftest_corrector_diagnostics",
    type=str,
    default="true",
    help=(
        "是否在现有DDIM Selftest中汇总"
        "逐步骤Corrector即时修正收益。"
    ),
)


# logging / diagnostics / mask control
parser.add_argument(
    "--log_every",
    type=int,
    default=20,
    help=(
        "训练和验证阶段simple日志及tqdm描述的更新间隔。"
        "第一个batch和最后一个batch始终打印；"
        "完整日志仍固定在每个epoch的0%/25%/50%/75%/100%位置打印。"
    ),
)
parser.add_argument("--norm_audit_every", type=int, default=1, help="每隔多少个 batch 执行一次归一化/反归一化一致性审计。")
parser.add_argument("--enable_norm_audit", type=str, default="true", help="是否在训练/验证/selftest 中检查 residual_norm、residual_raw、y_base/y_true 反归一化的一致性。")
parser.add_argument("--use_ocean_mask_loss", type=str, default="true", help="是否使用 map 海陆掩码，只在海洋区域计算 diffusion loss。")
parser.add_argument("--mask_noise", type=str, default="true", help="扩散加噪时是否把陆地区域 noise 置零。")
parser.add_argument(
    "--mask_condition",
    type=str,
    default="true",
    help=(
        "输入diffusion model前是否对条件场使用海陆掩码。"
        "true时同时对完整157通道y_base以及完整12步"
        "x_hist使用对应157通道海陆mask。"
    ),
)
parser.add_argument("--mask_generated_residual", type=str, default="true", help="selftest 采样后是否把生成 residual 的陆地区域置零。")
parser.add_argument("--print_selftest_flow_series", type=str, default="true", help="selftest 时打印完整 UKT flow 序列。")

# time profiling / bottleneck diagnosis
parser.add_argument(
    "--enable_time_profile",
    type=str,
    default="false",
    help=(
        "是否开启逐样本时间诊断模式。"
        "开启后，每个batch都会打印当前各阶段耗时、"
        "当前epoch截至该位置的平均每样本耗时和阶段占比，"
        "并在epoch结束打印跨rank平均结果。"
    ),
)
parser.add_argument(
    "--time_profile_sync_cuda",
    type=str,
    default="true",
    help=(
        "各阶段计时前是否执行torch.cuda.synchronize()。"
        "true计时更准确，但会破坏CPU/GPU异步流水并拖慢训练；"
        "建议只在短时间诊断运行中开启。"
    ),
)
parser.add_argument(
    "--time_profile_rank0_only",
    type=str,
    default="true",
    help=(
        "true时只打印rank0逐样本时间；"
        "false时所有rank都逐样本打印。"
        "epoch末汇总始终跨全部rank。"
    ),
)
parser.add_argument(
    "--time_profile_warmup_batches",
    type=int,
    default=5,
    help=(
        "每个train/valid阶段开头视为warm-up的batch数量。"
        "warm-up仍逐batch打印并计入all平均，"
        "但不计入steady稳定阶段平均。"
    ),
)
parser.add_argument(
    "--time_profile_ddp_pre_forward_barrier",
    type=str,
    default="true",
    help=(
        "诊断模式下是否在forward前执行DDP barrier。"
        "用于把慢rank造成的等待单独记录为ddp_pre_forward_wait，"
        "避免将等待错误归入其他rank的forward_loss。"
    ),
)
parser.add_argument(
    "--time_profile_print_dataset_each",
    type=str,
    default="true",
    help=(
        "是否在每个时间诊断日志中打印batch内每个样本的"
        "Dataset路径检查、文件读取、张量准备和总耗时。"
    ),
)
# 独立Direct-only模式只要求数据和旧UKT路径，不要求扩散训练参数。
_cache_preparser = argparse.ArgumentParser(add_help=False)
_cache_preparser.add_argument("--execution_mode", default="train")
_cache_pre_args, _ = _cache_preparser.parse_known_args()
if _cache_pre_args.execution_mode == "initial_direct_flow_cache":
    _cache_required = {"x_hist_frames_path", "ukt_state_dict_path"}
    for _action in parser._actions:
        if _action.required and _action.dest not in _cache_required:
            _action.required = False
    parser.set_defaults(
        make_save_dir="false", rfv1_dataset_dir="",
        ema_decay=0.995, experiment_seed=20260901,
        candidate_save_epochs="5", lambda_corrector_v=0.0,
        lambda_corrector_flow=0.0, lambda_v_denoise=1.0,
        lambda_v_structure=0.0, structure_scale_weights="0.5,0.3,0.2",
        structure_ukt_region_boost=0.0, lambda_flow=0.0,
        flow_high_noise_start_t=700, flow_high_noise_end_t=900,
        flow_high_noise_min_weight=1.0,
        flow_epoch_anneal_start_epoch=20, flow_epoch_anneal_end_epoch=70,
        flow_epoch_min_weight=1.0, flow_lead_weights=",".join(["1.0"] * 12),
        p2_gamma=0.0, p2_k=1.0,
        code_version=f"{MODEL_VERSION}_INITIAL_DIRECT_FLOW_CACHE",
    )
args = parser.parse_args()

# basic args
execution_mode = str(args.execution_mode)
initial_direct_flow_cache_dir = str(args.initial_direct_flow_cache_dir).strip()
direct_flow_cache_batch_size = int(args.direct_flow_cache_batch_size)
if direct_flow_cache_batch_size <= 0:
    raise ValueError("--direct_flow_cache_batch_size must be positive")
if execution_mode == "initial_direct_flow_cache" and not initial_direct_flow_cache_dir:
    raise ValueError("cache mode requires --initial_direct_flow_cache_dir")
test_mode = str2bool(args.test_mode)
use_amp = str2bool(args.use_amp)
make_save_dir = str2bool(args.make_save_dir) and execution_mode == "train"

experiment_seed = int(
    args.experiment_seed
)

cudnn_benchmark = str2bool(
    args.cudnn_benchmark
)

cudnn_deterministic = str2bool(
    args.cudnn_deterministic
)

deterministic_algorithms = str2bool(
    args.deterministic_algorithms
)

resume = str2bool(args.resume)
resume_ckpt = str(args.resume_ckpt).strip()
resume_extra_epochs = int(args.resume_extra_epochs)
resume_save_dir = str(args.resume_save_dir).strip()
resume_strict_load = str2bool(args.resume_strict_load)
resume_load_optimizer = str2bool(args.resume_load_optimizer)
resume_load_scaler = str2bool(args.resume_load_scaler)
resume_load_scheduler = str2bool(args.resume_load_scheduler)
resume_restore_rng = str2bool(args.resume_restore_rng)
resume_check_config = str2bool(args.resume_check_config)

if resume:
    if resume_ckpt == "":
        raise ValueError("--resume true requires --resume_ckpt /path/to/latest.pt")
    if not os.path.isfile(resume_ckpt):
        raise FileNotFoundError(f"resume_ckpt not found: {resume_ckpt}")
    if resume_extra_epochs < 0:
        raise ValueError(f"resume_extra_epochs must be >= 0, got {resume_extra_epochs}")

batch_size = int(args.batch_size)
flow_stats_batch_size = int(
    args.flow_stats_batch_size
)
epoch_num = int(args.epoch_num)
lr = float(args.lr)
weight_decay = float(args.weight_decay)
num_workers = int(args.num_workers)
grad_clip = float(args.grad_clip)
ema_decay = float(args.ema_decay)
lr_scheduler = str(
    args.lr_scheduler
).strip().lower()
lr_milestones = [
    int(value.strip())
    for value in str(
        args.lr_milestones
    ).split(",")
    if value.strip() != ""
]
lr_gamma = float(args.lr_gamma)
candidate_save_epochs = sorted(
    {
        int(value.strip())
        for value in str(
            args.candidate_save_epochs
        ).split(",")
        if value.strip() != ""
    }
)
train_sampler_mode = str(
    args.train_sampler_mode
).strip()
train_block_size = int(
    args.train_block_size
)
train_sampler_seed = int(
    args.train_sampler_seed
)
fixed_valid_diffusion = str2bool(
    args.fixed_valid_diffusion
)
valid_t_seed = int(
    args.valid_t_seed
)
valid_noise_seed = int(
    args.valid_noise_seed
)

train_t_sampling_mode = str(
    args.train_t_sampling_mode
).strip().lower()

input_len = int(args.input_len)
output_len = int(args.output_len)
valid_raw_steps = int(args.valid_raw_steps)
test_raw_steps = int(args.test_raw_steps)

rfv1_dataset_dir = os.path.abspath(
    str(args.rfv1_dataset_dir).strip()
)

residual_stats_path = str(
    args.residual_stats_path
).strip()

x_hist_frames_path = os.path.abspath(
    str(args.x_hist_frames_path).strip()
)

x_hist_frames_start_idx = int(
    args.x_hist_frames_start_idx
)

ukt_state_dict_path = os.path.abspath(
    str(args.ukt_state_dict_path).strip()
)

old_ukt_strict_load = str2bool(
    args.old_ukt_strict_load
)

old_ukt_use_amp = str2bool(
    args.old_ukt_use_amp
)
old_ukt_lr = float(args.old_ukt_lr)
old_ukt_clip_value = float(args.old_ukt_clip_value)

lambda_old_flow12 = float(args.lambda_old_flow12)
if not np.isfinite(lambda_old_flow12) or lambda_old_flow12 < 0:
    raise ValueError("lambda_old_flow12 must be finite and >= 0")
old_ukt_flow_lead_weights = [
    float(value.strip())
    for value in str(args.old_ukt_flow_lead_weights).split(",")
    if value.strip()
]
if (len(old_ukt_flow_lead_weights) != output_len
        or not all(np.isfinite(w) and w > 0.0 for w in old_ukt_flow_lead_weights)):
    raise ValueError("old_ukt_flow_lead_weights requires 12 finite positive values")
old_ukt_flow_lead_weights = (
    np.asarray(old_ukt_flow_lead_weights, dtype=np.float64)
    / np.mean(old_ukt_flow_lead_weights)
).tolist()
lambda_old_v12 = float(args.lambda_old_v12)
if not np.isfinite(lambda_old_v12) or lambda_old_v12 < 0:
    raise ValueError(
        "lambda_old_v12 must be finite and >= 0"
    )
old_v12_reference_override = float(args.old_v12_reference_override)
if not np.isfinite(old_v12_reference_override) or old_v12_reference_override < 0:
    raise ValueError("--old_v12_reference_override must be finite and >= 0")
old_v12_reference_scale = 1.0

joint_alpha = float(args.joint_alpha)
joint_grad_mode = str(args.joint_grad_mode)
weak_feedback_max_ratio = float(args.weak_feedback_max_ratio)
lambda_ddim_center = float(args.lambda_ddim_center)
ddim_center_negative_weight = float(args.ddim_center_negative_weight)
ddim_center_positive_tolerance_sv = float(args.ddim_center_positive_tolerance_sv)
lambda_ddim_amplitude = float(args.lambda_ddim_amplitude)
ddim_amplitude_quantile = float(args.ddim_amplitude_quantile)
ddim_center_every = int(args.ddim_center_every)
ddim_center_members = int(args.ddim_center_members)
ddim_center_steps = int(args.ddim_center_steps)
ddim_center_grad_steps = int(args.ddim_center_grad_steps)

if not np.isfinite(joint_alpha) or not 0.0 <= joint_alpha <= 1.0:
    raise ValueError("--joint_alpha must be finite and in [0,1]")

if joint_grad_mode not in ("standard", "weak", "isolated"):
    raise ValueError(f"Invalid joint_grad_mode={joint_grad_mode}")

if joint_alpha < 1.0:
    if lambda_old_flow12 == 0.0 and lambda_old_v12 == 0.0:
        raise ValueError(
            "Direct supervision is enabled by joint_alpha < 1, "
            "but both Direct loss weights are zero. "
            "Enable at least one Direct loss."
        )

if joint_alpha == 1.0 and joint_grad_mode != "standard":
    raise ValueError(
        "--joint_alpha 1 requires --joint_grad_mode standard"
    )

if joint_grad_mode == "weak":
    if (
        not np.isfinite(weak_feedback_max_ratio)
        or weak_feedback_max_ratio < 0.0
    ):
        raise ValueError(
            "--weak_feedback_max_ratio must be finite and >= 0"
        )
if not np.isfinite(lambda_ddim_center) or lambda_ddim_center < 0.0:
    raise ValueError("--lambda_ddim_center must be finite and >= 0")
if lambda_ddim_center > 0.0:
    if (
        not np.isfinite(ddim_center_negative_weight)
        or ddim_center_negative_weight < 0.0
    ):
        raise ValueError(
            "--ddim_center_negative_weight must be finite and >= 0"
        )
if not np.isfinite(ddim_center_positive_tolerance_sv) or ddim_center_positive_tolerance_sv < 0.0:
    raise ValueError("--ddim_center_positive_tolerance_sv must be finite and >= 0")
if not np.isfinite(lambda_ddim_amplitude) or lambda_ddim_amplitude < 0.0:
    raise ValueError("--lambda_ddim_amplitude must be finite and >= 0")
if not np.isfinite(ddim_amplitude_quantile) or not 0.0 < ddim_amplitude_quantile < 1.0:
    raise ValueError("--ddim_amplitude_quantile must be strictly between 0 and 1")
if ddim_center_every < 1 or ddim_center_members < 2:
    raise ValueError("--ddim_center_every must be >=1 and members must be >=2")
if not 2 <= ddim_center_steps <= int(args.diffusion_steps):
    raise ValueError("--ddim_center_steps must be in [2,diffusion_steps]")
if not 1 <= ddim_center_grad_steps <= ddim_center_steps:
    raise ValueError("--ddim_center_grad_steps must be in [1,ddim_center_steps]")

enable_joint_gradient_audit = str2bool(args.enable_joint_gradient_audit)
joint_gradient_audit_every = int(args.joint_gradient_audit_every)
joint_gradient_audit_param_tensors = int(args.joint_gradient_audit_param_tensors)
if joint_gradient_audit_every <= 0 or joint_gradient_audit_param_tensors <= 0:
    raise ValueError("V-only joint gradient audit interval/count must be positive")
if old_ukt_lr <= 0.0 or old_ukt_clip_value <= 0.0:
    raise ValueError("old_ukt_lr and old_ukt_clip_value must be positive")

if residual_stats_path == "":
    residual_stats_path = os.path.join(
        rfv1_dataset_dir,
        "rfv1_residual_stats.pt",
    )
else:
    residual_stats_path = os.path.abspath(
        residual_stats_path
    )

diffusion_steps = int(args.diffusion_steps)
base_channels = int(args.base_channels)
time_dim = int(args.time_dim)
prediction_type = str(args.prediction_type).lower().strip()
beta_schedule = str(args.beta_schedule).lower().strip()
beta_start = float(args.beta_start)
beta_end = float(args.beta_end)
rescale_betas_zero_snr = str2bool(
    args.rescale_betas_zero_snr
)
groups = int(args.groups)
dropout = float(args.dropout)
use_mid_attention = str2bool(args.use_mid_attention)
use_temporal_mid_attention = str2bool(
    args.use_temporal_mid_attention
)
out_init_std = float(args.out_init_std)

corrector_condition_channels = int(
    args.corrector_condition_channels
)

corrector_spatial_channels = tuple(
    int(value.strip())
    for value in args.corrector_spatial_channels.split(",")
    if value.strip()
)

corrector_tcn_layers = int(
    args.corrector_tcn_layers
)

corrector_use_ukt_condition = str2bool(
    args.corrector_use_ukt_condition
)

enable_corrector = str2bool(
    args.enable_corrector
)

if enable_corrector:
    raise ValueError(
        "V30 only supports NoCorrector. "
        "Use --enable_corrector false."
    )

lambda_corrector_v = float(
    args.lambda_corrector_v
)

lambda_corrector_flow = float(
    args.lambda_corrector_flow
)
lambda_v_denoise = float(
    args.lambda_v_denoise
)

lambda_v_structure = float(
    args.lambda_v_structure
)

structure_scale_weights = [
    float(value.strip())
    for value in str(
        args.structure_scale_weights
    ).split(",")
    if value.strip() != ""
]

structure_ukt_region_boost = float(
    args.structure_ukt_region_boost
)

lambda_flow = float(
    args.lambda_flow
)

flow_high_noise_start_t = int(
    args.flow_high_noise_start_t
)

flow_high_noise_end_t = int(
    args.flow_high_noise_end_t
)

flow_high_noise_min_weight = float(
    args.flow_high_noise_min_weight
)

flow_epoch_anneal_start_epoch = int(
    args.flow_epoch_anneal_start_epoch
)

flow_epoch_anneal_end_epoch = int(
    args.flow_epoch_anneal_end_epoch
)

flow_epoch_min_weight = float(
    args.flow_epoch_min_weight
)

flow_label_cache_path_arg = str(args.flow_label_cache_path).strip()
flow_label_cache_path = (
    os.path.abspath(flow_label_cache_path_arg)
    if flow_label_cache_path_arg else ""
)

flow_label_cache_mode = str(
    args.flow_label_cache_mode
).strip().lower()

enable_flow_gradient_audit = str2bool(
    args.enable_flow_gradient_audit
)

flow_lead_weights = [
    float(value.strip())
    for value in str(
        args.flow_lead_weights
    ).split(",")
    if value.strip() != ""
]

enable_flow_distribution_audit = str2bool(
    args.enable_flow_distribution_audit
)

p2_gamma = float(
    args.p2_gamma
)

p2_k = float(
    args.p2_k
)

lambda_energy = float(args.lambda_energy)
energy_quantile = float(args.energy_quantile)
energy_max_t = int(args.energy_max_t)

if joint_grad_mode in ("standard", "weak") and lambda_energy > 0.0:
    raise ValueError(
        "S2 cross-model feedback requires --lambda_energy 0. "
        "Only the standard denoising loss may feed back to Direct."
    )

if not np.isfinite(lambda_energy) or lambda_energy < 0:
    raise ValueError(
        "lambda_energy must be finite and >= 0"
    )
if not 0.0 < energy_quantile < 1.0:
    raise ValueError(
        "energy_quantile must be between 0 and 1"
    )
if not 0 <= energy_max_t < int(args.diffusion_steps):
    raise ValueError(
        "energy_max_t must be in [0, diffusion_steps-1]"
    )



code_version = str(args.code_version).strip()

if code_version == "":
    raise ValueError(
        "--code_version must be a non-empty experiment label."
    )
if (
    FLOW_LABEL_ASSEMBLY_CONFIG["allow_oracle_leakage"]
    and "ORACLE_LEAKAGE_NOT_FORECAST" not in code_version
):
    raise ValueError(
        "Oracle Flow assembly requires "
        "ORACLE_LEAKAGE_NOT_FORECAST in --code_version"
    )

enable_epoch_selftest = str2bool(args.enable_epoch_selftest)
selftest_every = int(args.selftest_every)
selftest_start_epoch = int(args.selftest_start_epoch)
selftest_split = str(args.selftest_split).strip().lower()
selftest_num_samples = int(args.selftest_num_samples)
selftest_batch_size = int(args.selftest_batch_size)
selftest_num_members = int(args.selftest_num_members)
selftest_sample_steps = int(args.selftest_sample_steps)
selftest_sampler = str(args.selftest_sampler).lower().strip()
selftest_eta = float(args.selftest_eta)
selftest_noise_seed = int(args.selftest_noise_seed)

selftest_corrector_diagnostics = str2bool(
    args.selftest_corrector_diagnostics
)


log_every = max(int(args.log_every), 1)
norm_audit_every = max(int(args.norm_audit_every), 1)
enable_norm_audit = str2bool(args.enable_norm_audit)
use_ocean_mask_loss = str2bool(args.use_ocean_mask_loss)
mask_noise = str2bool(args.mask_noise)
mask_condition = str2bool(args.mask_condition)
mask_generated_residual = str2bool(args.mask_generated_residual)
print_selftest_flow_series = str2bool(args.print_selftest_flow_series)

enable_time_profile = str2bool(args.enable_time_profile)
time_profile_sync_cuda = str2bool(args.time_profile_sync_cuda)
time_profile_rank0_only = str2bool(args.time_profile_rank0_only)
time_profile_warmup_batches = max(
    int(args.time_profile_warmup_batches),
    0,
)
time_profile_ddp_pre_forward_barrier = str2bool(
    args.time_profile_ddp_pre_forward_barrier
)
time_profile_print_dataset_each = str2bool(
    args.time_profile_print_dataset_each
)


if experiment_seed < 0:
    raise ValueError(
        "experiment_seed must be >= 0, "
        f"got {experiment_seed}"
    )

if valid_t_seed < 0:
    raise ValueError(
        f"valid_t_seed must be >= 0, got {valid_t_seed}"
    )

if valid_noise_seed < 0:
    raise ValueError(
        f"valid_noise_seed must be >= 0, got {valid_noise_seed}"
    )

if prediction_type != "v":
    raise ValueError(
        "This experiment requires --prediction_type v; "
        f"got {prediction_type!r}"
    )
if (
    not np.isfinite(ema_decay)
    or not 0.0 < ema_decay < 1.0
):
    raise ValueError(
        "ema_decay must be finite and in (0,1), "
        f"got {ema_decay}"
    )

if lr_scheduler == "multistep":
    if len(lr_milestones) <= 0:
        raise ValueError(
            "lr_milestones must be non-empty when "
            "lr_scheduler=multistep."
        )

    if any(
        milestone <= 0
        for milestone in lr_milestones
    ):
        raise ValueError(
            "all lr_milestones must be positive, "
            f"got {lr_milestones}"
        )

    if lr_milestones != sorted(
        set(lr_milestones)
    ):
        raise ValueError(
            "lr_milestones must be strictly increasing "
            f"without duplicates, got {lr_milestones}"
        )

if not 0.0 < lr_gamma < 1.0:
    raise ValueError(
        f"lr_gamma must be in (0,1), got {lr_gamma}"
    )

if len(candidate_save_epochs) <= 0:
    raise ValueError(
        "candidate_save_epochs must contain at least one epoch."
    )

if any(
    epoch_value <= 0
    for epoch_value in candidate_save_epochs
):
    raise ValueError(
        "candidate_save_epochs must contain only positive epochs, "
        f"got {candidate_save_epochs}"
    )



if train_t_sampling_mode != "uniform":
    raise ValueError(
        "RFV_Vonly_21 only supports uniform training timestep sampling, "
        f"got {train_t_sampling_mode}"
    )

if train_sampler_mode == "block_shuffle_distributed":
    if train_block_size <= 0:
        raise ValueError(
            f"train_block_size must be > 0, got {train_block_size}"
        )

    if train_block_size % batch_size != 0:
        raise ValueError(
            "train_block_size must be divisible by "
            "batch_size so that every local batch remains "
            "inside one continuous block, "
            f"got train_block_size={train_block_size}, "
            f"batch_size={batch_size}"
        )

if input_len != 12 or output_len != 12:
    raise ValueError(
        f"RFV1 第一版固定 12 报 12，got input_len={input_len}, output_len={output_len}"
    )

if diffusion_steps <= 0:
    raise ValueError(
        f"diffusion_steps must be > 0, got {diffusion_steps}"
    )

if fixed_valid_diffusion and diffusion_steps != 1000:
    raise ValueError(
        "当前固定验证t分箱按0-999设计，"
        "要求diffusion_steps=1000，"
        f"got {diffusion_steps}"
    )

if selftest_every <= 0:
    raise ValueError(
        f"selftest_every must be > 0, got {selftest_every}"
    )

if selftest_sample_steps <= 0:
    raise ValueError(
        "selftest_sample_steps must be > 0, "
        f"got {selftest_sample_steps}"
    )

if selftest_num_samples <= 0:
    raise ValueError(
        f"selftest_num_samples must be > 0, got {selftest_num_samples}"
    )

if selftest_batch_size <= 0:
    raise ValueError(
        f"selftest_batch_size must be > 0, got {selftest_batch_size}"
    )

if selftest_num_members <= 1:
    raise ValueError(
        "RFV_Vonly_21 fair CRPS requires "
        "selftest_num_members >= 2, "
        f"got {selftest_num_members}"
    )



if (
    selftest_sampler == "ddpm"
    and selftest_sample_steps != diffusion_steps
):
    raise ValueError(
        "DDPM selftest does not support skipped steps: "
        f"selftest_sample_steps={selftest_sample_steps}, "
        f"diffusion_steps={diffusion_steps}. "
        "Use --selftest_sampler ddim for fewer steps, "
        "or set --selftest_sample_steps equal to diffusion_steps."
    )

if flow_stats_batch_size <= 0:
    raise ValueError(
        "flow_stats_batch_size must be > 0, "
        f"got {flow_stats_batch_size}"
    )

if lambda_v_denoise <= 0.0:
    raise ValueError(
        "lambda_v_denoise must be > 0, "
        f"got {lambda_v_denoise}"
    )

if lambda_v_structure < 0.0:
    raise ValueError(
        "lambda_v_structure must be >= 0, "
        f"got {lambda_v_structure}"
    )

if (
    corrector_condition_channels <= 0
    or len(corrector_spatial_channels) != 3
    or any(
        ch <= 0
        for ch in corrector_spatial_channels
    )
    or corrector_tcn_layers < 1
):
    raise ValueError(
        "V27 Corrector requires positive condition channels, "
        "three positive spatial channels, "
        "and positive TCN layer count"
    )

if (
    selftest_corrector_diagnostics
    and enable_epoch_selftest
    and selftest_sampler != "ddim"
):
    raise ValueError(
        "V27 step diagnostics currently require "
        "--selftest_sampler ddim"
    )

if any(
    not np.isfinite(w) or w < 0.0
    for w in (
        lambda_corrector_v,
        lambda_corrector_flow,
    )
):
    raise ValueError(
        "Corrector loss weights must be finite and >= 0"
    )



if len(structure_scale_weights) != 3:
    raise ValueError(
        "structure_scale_weights must contain exactly 3 values "
        "for full/2x/4x spatial scales, "
        f"got {structure_scale_weights}"
    )

if not all(
    np.isfinite(value)
    and float(value) >= 0.0
    for value in structure_scale_weights
):
    raise ValueError(
        "all structure_scale_weights must be finite and >= 0, "
        f"got {structure_scale_weights}"
    )

structure_scale_weight_sum = float(
    np.sum(structure_scale_weights)
)

if not np.isclose(
    structure_scale_weight_sum,
    1.0,
    rtol=0.0,
    atol=1e-6,
):
    raise ValueError(
        "structure_scale_weights must sum to 1 so that "
        "multi-scale aggregation does not silently change "
        "the overall structure-loss scale; "
        f"got sum={structure_scale_weight_sum:.8f}, "
        f"weights={structure_scale_weights}"
    )

if (
    not np.isfinite(structure_ukt_region_boost)
    or structure_ukt_region_boost < 0.0
):
    raise ValueError(
        "structure_ukt_region_boost must be finite and >= 0, "
        f"got {structure_ukt_region_boost}"
    )

if lambda_flow != 0.0 or lambda_v_structure != 0.0:
    raise ValueError(
        "RFV_Vonly_32_joint requires --lambda_flow 0 and "
        "--lambda_v_structure 0"
    )

if not (
    0
    <= flow_high_noise_start_t
    < flow_high_noise_end_t
    < diffusion_steps
):
    raise ValueError(
        "Flow timestep weighting requires "
        "0 <= start_t < end_t < diffusion_steps, "
        f"got start/end/steps="
        f"{flow_high_noise_start_t}/"
        f"{flow_high_noise_end_t}/"
        f"{diffusion_steps}"
    )

if (
    not np.isfinite(flow_high_noise_min_weight)
    or not 0.0 <= flow_high_noise_min_weight <= 1.0
):
    raise ValueError(
        "flow_high_noise_min_weight must be finite and in [0,1], "
        f"got {flow_high_noise_min_weight}"
    )

if not (
    1
    <= flow_epoch_anneal_start_epoch
    < flow_epoch_anneal_end_epoch
):
    raise ValueError(
        "Flow epoch annealing requires "
        "1 <= start_epoch < end_epoch, "
        f"got {flow_epoch_anneal_start_epoch}/"
        f"{flow_epoch_anneal_end_epoch}"
    )

if (
    not np.isfinite(flow_epoch_min_weight)
    or not 0.0 <= flow_epoch_min_weight <= 1.0
):
    raise ValueError(
        "flow_epoch_min_weight must be finite and in [0,1], "
        f"got {flow_epoch_min_weight}"
    )

# V31总Flow监督不再随timestep或epoch减弱。
# 保留旧参数接口，但两个floor都必须为1。
# lambda_flow仍然由训练命令自由配置。
if (
    not np.isclose(
        flow_high_noise_min_weight,
        1.0,
        rtol=0.0,
        atol=1e-8,
    )
    or not np.isclose(
        flow_epoch_min_weight,
        1.0,
        rtol=0.0,
        atol=1e-8,
    )
):
    raise ValueError(
        "RFV_Vonly_31 requires "
        "--flow_high_noise_min_weight 1.0 and "
        "--flow_epoch_min_weight 1.0. "
        "Flow supervision must not decay "
        "with timestep or epoch."
    )



if len(flow_lead_weights) != output_len:
    raise ValueError(
        "flow_lead_weights must contain exactly "
        f"{output_len} values, got {flow_lead_weights}"
    )

if (
    not all(
        np.isfinite(value)
        and float(value) > 0.0
        for value in flow_lead_weights
    )
):
    raise ValueError(
        "all flow_lead_weights must be finite and > 0, "
        f"got {flow_lead_weights}"
    )

flow_lead_weight_mean = float(
    np.mean(flow_lead_weights)
)

if not np.isclose(
    flow_lead_weight_mean,
    1.0,
    rtol=0.0,
    atol=1e-6,
):
    raise ValueError(
        "flow_lead_weights must have mean=1 so that "
        "lead reweighting does not change the overall Flow-loss scale; "
        f"got mean={flow_lead_weight_mean:.8f}, "
        f"weights={flow_lead_weights}"
    )

if p2_gamma < 0.0:
    raise ValueError(
        f"p2_gamma must be >= 0, got {p2_gamma}"
    )

if p2_k <= 0.0:
    raise ValueError(
        f"p2_k must be > 0, got {p2_k}"
    )



if lambda_ddim_center > 0.0 or lambda_ddim_amplitude > 0.0:
    if prediction_type != "v":
        raise ValueError(
            "DDIM UKT auxiliary training currently requires v-prediction"
        )

    if not rescale_betas_zero_snr:
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                "[Warning] DDIM UKT auxiliary training is enabled "
                "without zero-terminal-SNR rescaling. "
                "Check the consistency between terminal noise "
                "and the Gaussian sampling initialization.",
                flush=True,
            )

if not np.isfinite(dropout) or not 0.0 <= dropout < 1.0:
    raise ValueError(f"dropout must be finite and in [0,1), got {dropout}")

if beta_schedule not in ("linear", "cosine"):
    raise ValueError(
        f"Unsupported beta_schedule={beta_schedule}"
    )

if beta_schedule == "linear":
    if not (
        np.isfinite(beta_start)
        and np.isfinite(beta_end)
        and 0.0 < beta_start <= beta_end < 1.0
    ):
        raise ValueError(
            "Linear beta schedule requires "
            "0 < beta_start <= beta_end < 1"
        )

if not hasattr(
    uktdiff_model,
    "RFV1FieldResidualVAEStyleDiffusion",
):
    raise AttributeError(
        "Current UKT_KuroshioDiff_model.py does not contain "
        "RFV1FieldResidualVAEStyleDiffusion. Please check model code/import path."
    )


# =============================================================================
# 2. Reproducibility / DDP / device
# =============================================================================

torch.backends.cudnn.benchmark = bool(
    cudnn_benchmark
)

torch.backends.cudnn.deterministic = bool(
    cudnn_deterministic
)

torch.use_deterministic_algorithms(
    bool(deterministic_algorithms),
    warn_only=False,
)

if args.distributed.lower() == "auto":
    distributed = ("WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1)
else:
    distributed = str2bool(args.distributed)

if distributed:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
else:
    local_rank = 0
    rank = 0
    world_size = 1
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

uktdiff_model.device = device
uktdiff_model.input_len = input_len
uktdiff_model.output_len = output_len


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    return rank == 0


def set_global_random_seed(
    seed,
):
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )


def _remove_module_prefix(state_dict):
    cleaned = {}

    for key, value in state_dict.items():
        key = str(key)

        if key.startswith("module."):
            key = key[len("module."):]

        cleaned[key] = value

    return cleaned


def _extract_old_ukt_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, torch.nn.Module):
        return checkpoint_obj.state_dict()

    if not isinstance(checkpoint_obj, dict):
        raise TypeError(
            "old UKT checkpoint must be a state_dict, "
            "a checkpoint dict, or a torch.nn.Module, "
            f"got {type(checkpoint_obj)}"
        )

    for key in [
        "model_state_dict",
        "state_dict",
        "net_state_dict",
        "model",
    ]:
        candidate = checkpoint_obj.get(
            key,
            None,
        )

        if isinstance(
            candidate,
            torch.nn.Module,
        ):
            return candidate.state_dict()

        if isinstance(candidate, dict):
            return candidate

    if len(checkpoint_obj) > 0 and all(
        torch.is_tensor(value)
        for value in checkpoint_obj.values()
    ):
        return checkpoint_obj

    raise KeyError(
        "cannot find old UKT state_dict in checkpoint; "
        f"available keys="
        f"{list(checkpoint_obj.keys())[:30]}"
    )


def build_frozen_old_ukt(
    state_dict_path,
    map_tensor,
):
    if not os.path.isfile(state_dict_path):
        raise FileNotFoundError(
            "ukt_state_dict_path not found: "
            f"{state_dict_path}"
        )

    try:
        checkpoint_obj = torch.load(
            state_dict_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint_obj = torch.load(
            state_dict_path,
            map_location="cpu",
        )

    state_dict = _remove_module_prefix(
        _extract_old_ukt_state_dict(
            checkpoint_obj
        )
    )

    old_ukt = (
        uktdiff_model.build_old_ukt_forecast_model(
            map_tensor=map_tensor,
        )
    )

    load_result = old_ukt.load_state_dict(
        state_dict,
        strict=False,
    )

    missing_keys = list(
        load_result.missing_keys
    )

    unexpected_keys = list(
        load_result.unexpected_keys
    )

    if old_ukt_strict_load and (
        len(missing_keys) > 0
        or len(unexpected_keys) > 0
    ):
        raise RuntimeError(
            "old UKT strict load failed:\n"
            f"missing_keys={missing_keys}\n"
            f"unexpected_keys={unexpected_keys}"
        )

    old_ukt = old_ukt.to(device)
    old_ukt.requires_grad_(False)
    old_ukt.rnn2.requires_grad_(True)
    old_ukt.v_branch_finetune_only = True
    old_ukt.train()

    trainable_names = [
        name for name, param in old_ukt.named_parameters()
        if param.requires_grad
    ]
    if not trainable_names or any(
        not name.startswith("rnn2.") for name in trainable_names
    ):
        raise RuntimeError("V-only freeze audit failed: only rnn2 may train")

    if is_main_process():
        print(
            "[V_only_freeze] "
            f"trainable_tensors={len(trainable_names)} "
            f"trainable_parameters={sum(p.numel() for p in old_ukt.parameters() if p.requires_grad)} "
            f"total_parameters={sum(p.numel() for p in old_ukt.parameters())}",
            flush=True,
        )
        print(
            "[old_ukt] "
            f"path={state_dict_path} "
            f"strict={old_ukt_strict_load} "
            f"use_amp={old_ukt_use_amp} "
            f"missing_keys={missing_keys} "
            f"unexpected_keys={unexpected_keys}",
            flush=True,
        )

    return old_ukt

# =============================================================================
# 3. Dataset
# =============================================================================

DATASET_PROFILE_KEYS = [
    "dataset_index_check",
    "dataset_memmap_read",
    "dataset_tensor_prepare",
    "dataset_total",
]


class BlockShuffleDistributedSampler(Sampler):
    """
    分布式块级随机Sampler。

    规则：
        1. 每个epoch随机打乱连续数据块；
        2. 块内样本严格保持连续；
        3. 原始块只分配给一个rank，不跨rank拆分；
        4. 只使用各rank自己的块进行本地补齐；
        5. 各rank样本数完全一致，并可被batch_size整除。
    """

    def __init__(
        self,
        dataset,
        num_replicas,
        rank,
        block_size=8,
        batch_size=1,
        shuffle=True,
        seed=0,
    ):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.block_size = int(block_size)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.dataset_size = int(len(dataset))

        if self.dataset_size <= 0:
            raise ValueError(
                "BlockShuffleDistributedSampler requires a non-empty dataset."
            )
        if self.num_replicas <= 0:
            raise ValueError(
                f"num_replicas must be > 0, got {self.num_replicas}"
            )
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError(
                f"rank={self.rank} is outside [0, {self.num_replicas})"
            )
        if self.block_size <= 0:
            raise ValueError(
                f"block_size must be > 0, got {self.block_size}"
            )
        if self.batch_size <= 0:
            raise ValueError(
                f"batch_size must be > 0, got {self.batch_size}"
            )
        if self.block_size % self.batch_size != 0:
            raise ValueError(
                "block_size must be divisible by batch_size, "
                f"got block_size={self.block_size}, "
                f"batch_size={self.batch_size}"
            )

        self.num_blocks = (
            self.dataset_size + self.block_size - 1
        ) // self.block_size

        if self.num_blocks < self.num_replicas:
            raise ValueError(
                "num_blocks must be >= num_replicas to keep original "
                "blocks non-overlapping across ranks, "
                f"got num_blocks={self.num_blocks}, "
                f"num_replicas={self.num_replicas}"
            )

        self.blocks_per_rank = (
            self.num_blocks + self.num_replicas - 1
        ) // self.num_replicas
        self.num_samples = self.blocks_per_rank * self.block_size
        self.total_size = self.num_samples * self.num_replicas

        sample_ids = getattr(self.dataset, "sample_ids", None)
        if sample_ids is not None:
            if len(sample_ids) != self.dataset_size:
                raise ValueError(
                    "dataset.sample_ids length does not match dataset length."
                )
            for idx in range(1, len(sample_ids)):
                if int(sample_ids[idx]) != int(sample_ids[idx - 1]) + 1:
                    raise ValueError(
                        "BlockShuffleDistributedSampler requires consecutive "
                        "dataset.sample_ids, but found "
                        f"{sample_ids[idx - 1]} and {sample_ids[idx]}."
                    )

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _build_blocks(self):
        blocks = []

        for block_start in range(
            0,
            self.dataset_size,
            self.block_size,
        ):
            block_end = min(
                block_start + self.block_size,
                self.dataset_size,
            )
            block = list(range(block_start, block_end))

            if len(block) < self.block_size:
                original_block = list(block)
                pad_count = self.block_size - len(block)
                block.extend(
                    original_block[idx % len(original_block)]
                    for idx in range(pad_count)
                )

            blocks.append(block)

        return blocks

    def _build_blocks_by_rank(self):
        blocks = self._build_blocks()

        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            block_order = torch.randperm(
                len(blocks),
                generator=generator,
            ).tolist()
            blocks = [blocks[idx] for idx in block_order]

        blocks_by_rank = [
            []
            for _ in range(self.num_replicas)
        ]

        for block_position, block in enumerate(blocks):
            owner_rank = block_position % self.num_replicas
            blocks_by_rank[owner_rank].append(block)

        for rank_idx, rank_blocks in enumerate(blocks_by_rank):
            original_block_count = len(rank_blocks)

            if original_block_count == 0:
                raise RuntimeError(
                    f"rank={rank_idx} received no original block."
                )

            while len(rank_blocks) < self.blocks_per_rank:
                repeat_idx = (
                    len(rank_blocks) - original_block_count
                ) % original_block_count
                rank_blocks.append(
                    list(rank_blocks[repeat_idx])
                )

        return blocks_by_rank

    def __iter__(self):
        blocks_by_rank = self._build_blocks_by_rank()
        rank_indices = [
            sample_idx
            for block in blocks_by_rank[self.rank]
            for sample_idx in block
        ]

        if len(rank_indices) != self.num_samples:
            raise RuntimeError(
                "rank sampler length mismatch: "
                f"rank={self.rank}, expected={self.num_samples}, "
                f"got={len(rank_indices)}"
            )

        return iter(rank_indices)


class NoPaddingDistributedEvalSampler(Sampler):
    """
    验证集专用的无补样分布式Sampler。

    与DistributedSampler(shuffle=False)不同：
        1. 不为了整除world_size复制样本；
        2. 每个验证sample_id全局只出现一次；
        3. 各rank样本数允许相差1。

    验证阶段必须直接调用model_ref而不是DDP包装器，
    避免各rank batch数量不一致时触发DDP forward同步。
    """

    def __init__(
        self,
        dataset,
        num_replicas,
        rank,
    ):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

        if self.num_replicas <= 0:
            raise ValueError(
                f"num_replicas must be > 0, got {self.num_replicas}"
            )

        if not 0 <= self.rank < self.num_replicas:
            raise ValueError(
                f"rank={self.rank} is outside "
                f"[0,{self.num_replicas})"
            )

        self.indices = list(
            range(
                self.rank,
                len(self.dataset),
                self.num_replicas,
            )
        )

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class RFV1FieldResidualDataset(Dataset):
    """
    仅使用完整归一化时间序列的RFV训练数据集。

    数据文件:
        x_hist_frames.npy
        shape=[N_time,157,61,105]
        dtype=float32

    对sample_id=s:
        x_hist = frames[s:s+input_len]
        y_true = frames[s+input_len:s+input_len+output_len]

    返回:
        x_hist
        y_true
        sample_id
        dataset_profile
    """

    def __init__(
        self,
        sample_ids,
        x_hist_frames_path,
        x_hist_frames_start_idx,
        input_len,
        output_len,
    ):
        self.sample_ids = [
            int(x)
            for x in sample_ids
        ]

        self.x_hist_frames_path = (
            os.path.abspath(
                str(x_hist_frames_path)
            )
        )

        self.x_hist_frames_start_idx = int(
            x_hist_frames_start_idx
        )

        self.input_len = int(
            input_len
        )

        self.output_len = int(
            output_len
        )

        self.total_len = (
            self.input_len
            + self.output_len
        )

        self._x_hist_frames = None
        self._memmap_header_validated = False

    def __len__(self):
        return len(
            self.sample_ids
        )

    def __getstate__(self):
        """
        Dataset被DataLoader worker复制时，
        不携带已经打开的memmap句柄。
        """
        state = self.__dict__.copy()

        state["_x_hist_frames"] = None
        state[
            "_memmap_header_validated"
        ] = False

        return state

    def _get_frames_memmap(self):
        if self._x_hist_frames is None:
            self._x_hist_frames = np.load(
                self.x_hist_frames_path,
                mmap_mode="r",
                allow_pickle=False,
            )

        if not self._memmap_header_validated:
            expected_tail = (
                157,
                61,
                105,
            )

            if self._x_hist_frames.ndim != 4:
                raise RuntimeError(
                    "x_hist_frames维数错误："
                    f"expected=4, "
                    f"got="
                    f"{self._x_hist_frames.ndim}, "
                    f"shape="
                    f"{self._x_hist_frames.shape}"
                )

            if tuple(
                self._x_hist_frames.shape[1:]
            ) != expected_tail:
                raise RuntimeError(
                    "x_hist_frames形状错误："
                    f"expected=[N,{expected_tail}], "
                    f"got="
                    f"{self._x_hist_frames.shape}"
                )

            if (
                self._x_hist_frames.dtype
                != np.float32
            ):
                raise RuntimeError(
                    "x_hist_frames类型错误："
                    f"expected=float32, "
                    f"got="
                    f"{self._x_hist_frames.dtype}"
                )

            self._memmap_header_validated = True

        return self._x_hist_frames

    def __getitem__(self, local_idx):
        dataset_total_start = (
            time.perf_counter()
        )

        sample_id = int(
            self.sample_ids[
                int(local_idx)
            ]
        )

        # -----------------------------------------------------
        # 1. 打开或复用完整时间序列memmap
        # -----------------------------------------------------
        memmap_open_start = (
            time.perf_counter()
        )

        frames = self._get_frames_memmap()

        memmap_open_time = (
            time.perf_counter()
            - memmap_open_start
        )

        # -----------------------------------------------------
        # 2. 计算并检查24帧完整样本下标
        # -----------------------------------------------------
        index_check_start = (
            time.perf_counter()
        )

        frame_local_start = (
            sample_id
            - self.x_hist_frames_start_idx
        )

        frame_local_end = (
            frame_local_start
            + self.total_len
        )

        frame_count = int(
            frames.shape[0]
        )

        if frame_local_start < 0:
            raise RuntimeError(
                "样本起始帧下标小于0："
                f"sample_id={sample_id}, "
                f"frames_start_idx="
                f"{self.x_hist_frames_start_idx}, "
                f"local_start="
                f"{frame_local_start}"
            )

        if frame_local_end > frame_count:
            raise RuntimeError(
                "24帧样本截取超出范围："
                f"sample_id={sample_id}, "
                f"local_range="
                f"[{frame_local_start},"
                f"{frame_local_end}), "
                f"frame_count={frame_count}"
            )

        recovered_global_start = (
            self.x_hist_frames_start_idx
            + frame_local_start
        )

        recovered_global_end = (
            self.x_hist_frames_start_idx
            + frame_local_end
        )

        expected_global_end = (
            sample_id
            + self.total_len
        )

        if (
            recovered_global_start
            != sample_id
            or recovered_global_end
            != expected_global_end
        ):
            raise RuntimeError(
                "完整序列下标映射错误："
                f"sample_id={sample_id}, "
                f"recovered_global_range="
                f"[{recovered_global_start},"
                f"{recovered_global_end}), "
                f"expected_global_range="
                f"[{sample_id},"
                f"{expected_global_end})"
            )

        index_check_time = (
            time.perf_counter()
            - index_check_start
        )

        # -----------------------------------------------------
        # 3. 一次连续读取24帧
        # -----------------------------------------------------
        memmap_read_start = (
            time.perf_counter()
        )

        sequence_array = np.array(
            frames[
                frame_local_start:
                frame_local_end
            ],
            dtype=np.float32,
            order="C",
            copy=True,
        )

        memmap_read_time = (
            memmap_open_time
            + time.perf_counter()
            - memmap_read_start
        )

        # -----------------------------------------------------
        # 4. 拆成历史12帧和未来真值12帧
        # -----------------------------------------------------
        tensor_prepare_start = (
            time.perf_counter()
        )

        sequence = torch.from_numpy(
            sequence_array
        )

        x_hist = sequence[
            :self.input_len
        ]

        y_true = sequence[
            self.input_len:
            self.total_len
        ]

        if tuple(x_hist.shape) != (
            self.input_len,
            157,
            61,
            105,
        ):
            raise RuntimeError(
                "x_hist形状错误："
                f"got={tuple(x_hist.shape)}"
            )

        if tuple(y_true.shape) != (
            self.output_len,
            157,
            61,
            105,
        ):
            raise RuntimeError(
                "y_true形状错误："
                f"got={tuple(y_true.shape)}"
            )

        tensor_prepare_time = (
            time.perf_counter()
            - tensor_prepare_start
        )

        dataset_total_time = (
            time.perf_counter()
            - dataset_total_start
        )

        dataset_profile = torch.tensor(
            [
                index_check_time,
                memmap_read_time,
                tensor_prepare_time,
                dataset_total_time,
            ],
            dtype=torch.float64,
        )

        return (
            x_hist,
            y_true,
            sample_id,
            dataset_profile,
        )
def get_file_list(path):
    return sorted(os.listdir(path))


def get_data_splits():
    v_dir = get_path(
        DATA_01_DIRECTORY,
        "UKT",
        "soda_whole",
        "NormalizedData",
        "01",
        "v",
    )
    data_num = len(get_file_list(v_dir))

    train_num = data_num - int(valid_raw_steps) - int(test_raw_steps)
    valid_num = int(valid_raw_steps)

    train_start = 0
    train_end = train_num
    valid_start = train_end
    valid_end = train_end + valid_num
    test_start = valid_end
    test_end = data_num

    total_len = input_len + output_len

    train_sample_ids = list(range(train_start, train_end - total_len + 1))
    valid_sample_ids = list(range(valid_start, valid_end - total_len + 1))
    test_sample_ids = list(range(test_start, test_end - total_len + 1))

    if len(train_sample_ids) <= 0 or len(valid_sample_ids) <= 0:
        raise RuntimeError(
            f"invalid split sample ids: train={len(train_sample_ids)}, "
            f"valid={len(valid_sample_ids)}, data_num={data_num}, total_len={total_len}"
        )

    return {
        "data_num": int(data_num),
        "train_raw_range": (int(train_start), int(train_end)),
        "valid_raw_range": (int(valid_start), int(valid_end)),
        "test_raw_range": (int(test_start), int(test_end)),
        "train_sample_ids": train_sample_ids,
        "valid_sample_ids": valid_sample_ids,
        "test_sample_ids": test_sample_ids,
    }


VALID_T_BIN_SPECS = [
    ("t000_399", 0, 399),
    ("t400_699", 400, 699),
    ("t700_799", 700, 799),
    ("t800_899", 800, 899),
    ("t900_999", 900, 999),
]

VALID_BIN_METRIC_KEYS = [
    "v_denoise",
    "v_x0_phys",
    "x0_rel",
    "pred_flow_mae",
    "direct_flow_mae",
    "flow_improve",
    "flow_improve_rate",
    "v_mae",
    "section_mae",
    "residual_raw_abs_ratio",
]

def build_fixed_validation_t_lookup(
    valid_sample_ids,
    timesteps,
    seed,
):
    """
    为验证集建立固定的sample_id -> t映射。

    先用linspace覆盖完整扩散区间，
    再固定打乱后绑定到sample_id。
    """
    sample_ids = [
        int(sample_id)
        for sample_id in valid_sample_ids
    ]

    sample_count = len(sample_ids)
    timesteps = int(timesteps)

    if sample_count <= 0:
        raise ValueError(
            "valid_sample_ids must be non-empty."
        )

    if timesteps <= 0:
        raise ValueError(
            f"timesteps must be > 0, got {timesteps}"
        )

    fixed_t = torch.linspace(
        0,
        timesteps - 1,
        steps=sample_count,
        dtype=torch.float64,
    ).round().long()

    generator = torch.Generator(
        device="cpu"
    )
    generator.manual_seed(
        int(seed)
    )

    permutation = torch.randperm(
        sample_count,
        generator=generator,
    )

    fixed_t = fixed_t[
        permutation
    ].tolist()

    return {
        int(sample_id): int(t_value)
        for sample_id, t_value in zip(
            sample_ids,
            fixed_t,
        )
    }


def build_fixed_validation_inputs(
    sample_id,
    residual_norm,
    valid_t_lookup,
):
    """
    根据sample_id即时生成固定t和固定noise。

    同一个sample_id不依赖epoch、batch位置、rank或GPU数量。
    """
    sample_ids = _sample_id_list(
        sample_id
    )

    if len(sample_ids) != int(
        residual_norm.size(0)
    ):
        raise RuntimeError(
            "sample_id batch size does not match "
            "residual_norm batch size: "
            f"ids={len(sample_ids)}, "
            f"B={int(residual_norm.size(0))}"
        )

    t_values = []

    noise = torch.empty_like(
        residual_norm
    )

    max_seed = (1 << 63) - 1

    for batch_idx, cur_sample_id in enumerate(
        sample_ids
    ):
        if int(cur_sample_id) not in valid_t_lookup:
            raise KeyError(
                "valid_t_lookup missing sample_id="
                f"{int(cur_sample_id)}"
            )

        t_values.append(
            int(
                valid_t_lookup[
                    int(cur_sample_id)
                ]
            )
        )

        sample_seed = (
            int(valid_noise_seed)
            + int(cur_sample_id) * 1_000_003
        ) % max_seed

        generator = torch.Generator(
            device=residual_norm.device
        )
        generator.manual_seed(
            int(sample_seed)
        )

        noise[
            batch_idx
        ] = torch.randn(
            residual_norm[
                batch_idx
            ].shape,
            generator=generator,
            device=residual_norm.device,
            dtype=residual_norm.dtype,
        )

    t_override = torch.tensor(
        t_values,
        device=residual_norm.device,
        dtype=torch.long,
    )

    return t_override, noise





def new_fixed_valid_bin_accum():
    return {
        bin_name: {
            "count": 0.0,
            **{
                key: 0.0
                for key in VALID_BIN_METRIC_KEYS
            },
        }
        for bin_name, _, _ in VALID_T_BIN_SPECS
    }


def add_fixed_valid_bin_accum(
    accum,
    t,
    metrics,
):
    t_cpu = (
        t.detach()
        .cpu()
        .long()
        .view(-1)
    )

    metric_cpu = {}

    for key in VALID_BIN_METRIC_KEYS:
        metric_name = (
            "valid_"
            + key
            + "_per_sample"
        )

        if metric_name not in metrics:
            raise KeyError(
                f"metrics missing {metric_name}"
            )

        metric_cpu[key] = (
            metrics[
                metric_name
            ]
            .detach()
            .cpu()
            .float()
            .view(-1)
        )

    for sample_idx, t_value in enumerate(
        t_cpu.tolist()
    ):
        matched = False

        for bin_name, t_min, t_max in (
            VALID_T_BIN_SPECS
        ):
            if int(t_min) <= int(t_value) <= int(t_max):
                accum[
                    bin_name
                ]["count"] += 1.0

                for key in VALID_BIN_METRIC_KEYS:
                    accum[
                        bin_name
                    ][key] += float(
                        metric_cpu[
                            key
                        ][sample_idx].item()
                    )

                matched = True
                break

        if not matched:
            raise RuntimeError(
                f"validation t={int(t_value)} "
                "does not belong to any bin."
            )


def reduce_fixed_valid_bin_accum(
    accum,
):
    flat_values = []

    for bin_name, _, _ in VALID_T_BIN_SPECS:
        flat_values.append(
            float(
                accum[
                    bin_name
                ]["count"]
            )
        )

        for key in VALID_BIN_METRIC_KEYS:
            flat_values.append(
                float(
                    accum[
                        bin_name
                    ][key]
                )
            )

    tensor = torch.tensor(
        flat_values,
        device=device,
        dtype=torch.float64,
    )

    if is_dist_avail_and_initialized():
        dist.all_reduce(
            tensor,
            op=dist.ReduceOp.SUM,
        )

    result = {}
    offset = 0

    overall_sum = {
        key: 0.0
        for key in VALID_BIN_METRIC_KEYS
    }
    overall_count = 0.0

    for bin_name, _, _ in VALID_T_BIN_SPECS:
        count = float(
            tensor[
                offset
            ].item()
        )
        offset += 1

        raw_sum = {}

        for key in VALID_BIN_METRIC_KEYS:
            raw_sum[key] = float(
                tensor[
                    offset
                ].item()
            )
            offset += 1

            overall_sum[
                key
            ] += raw_sum[
                key
            ]

        overall_count += count
        count_safe = max(
            count,
            1.0,
        )

        result[
            bin_name
        ] = {
            "count": count,
            **{
                key: raw_sum[key] / count_safe
                for key in VALID_BIN_METRIC_KEYS
            },
        }

    overall_count_safe = max(
        overall_count,
        1.0,
    )

    result["overall"] = {
        "count": overall_count,
        **{
            key: overall_sum[key]
            / overall_count_safe
            for key in VALID_BIN_METRIC_KEYS
        },
    }

    return result


def print_fixed_valid_bin_stats(
    epoch,
    stats,
):
    if not is_main_process():
        return

    for bin_name, _, _ in VALID_T_BIN_SPECS:
        cur = stats[
            bin_name
        ]

        print(
            "[fixed_valid_t_bin] "
            f"epoch={int(epoch)} "
            f"bin={bin_name} "
            f"samples={int(cur['count'])} "
            f"v_den={cur['v_denoise']:.4e} "
            f"v_x0_phys={cur['v_x0_phys']:.4e} "
            f"x0_rel={cur['x0_rel']:.4e} "
            f"flow_mae pred/direct="
            f"{cur['pred_flow_mae']:.4e}/"
            f"{cur['direct_flow_mae']:.4e} "
            f"flow_improve={cur['flow_improve']:.4e} "
            f"flow_improve_rate="
            f"{cur['flow_improve_rate']:.4f} "
            f"v_mae={cur['v_mae']:.4e} "
            f"section_mae={cur['section_mae']:.4e} "
            f"residual_raw_ratio="
            f"{cur['residual_raw_abs_ratio']:.4f}",
            flush=True,
        )

    overall = stats[
        "overall"
    ]

    print(
        "[fixed_valid_overall] "
        f"epoch={int(epoch)} "
        f"samples={int(overall['count'])} "
        f"flow_mae pred/direct="
        f"{overall['pred_flow_mae']:.6e}/"
        f"{overall['direct_flow_mae']:.6e} "
        f"flow_improve={overall['flow_improve']:.6e} "
        f"flow_improve_rate="
        f"{overall['flow_improve_rate']:.4f} "
        f"v_mae={overall['v_mae']:.6e} "
        f"section_mae={overall['section_mae']:.6e}",
        flush=True,
    )


# =============================================================================
# 4. Normalization utilities / map mask / diagnostics
# =============================================================================

def load_residual_stats(
    stats_path,
    target_device,
):
    """
    从原157通道残差统计文件中只提取V通道39:78。

    返回:
        mean_5d/std_5d:
            [1,12,39,1,1]
    """
    if not os.path.isfile(stats_path):
        raise FileNotFoundError(
            f"residual_stats_path not found: {stats_path}"
        )

    obj = torch.load(
        stats_path,
        map_location="cpu",
    )

    for key in [
        "residual_mean",
        "residual_std",
    ]:
        if key not in obj:
            raise KeyError(
                f"residual stats missing key={key}, "
                f"available={list(obj.keys())}"
            )

    residual_mean_all = (
        obj["residual_mean"].float()
    )

    residual_std_all = (
        obj["residual_std"]
        .float()
        .clamp_min(1e-6)
    )

    expected_full_shape = (
        output_len,
        157,
        1,
        1,
    )

    if tuple(
        residual_mean_all.shape
    ) != expected_full_shape:
        raise RuntimeError(
            "residual_mean expected "
            f"{expected_full_shape}, "
            f"got {tuple(residual_mean_all.shape)}"
        )

    if tuple(
        residual_std_all.shape
    ) != expected_full_shape:
        raise RuntimeError(
            "residual_std expected "
            f"{expected_full_shape}, "
            f"got {tuple(residual_std_all.shape)}"
        )

    residual_mean_v = (
        residual_mean_all[
            :,
            39:78,
        ]
        .contiguous()
    )

    residual_std_v = (
        residual_std_all[
            :,
            39:78,
        ]
        .contiguous()
        .clamp_min(1e-6)
    )

    residual_stats = {
        "mean_5d": (
            residual_mean_v
            .view(
                1,
                output_len,
                39,
                1,
                1,
            )
            .to(target_device)
        ),
        "std_5d": (
            residual_std_v
            .view(
                1,
                output_len,
                39,
                1,
                1,
            )
            .to(target_device)
        ),
        "raw_obj": obj,
        "source_channel_slice": (
            39,
            78,
        ),
        "residual_channels": 39,
    }

    if is_main_process():
        print(
            "[residual_stats_vonly] "
            f"path={stats_path} "
            f"full_shape="
            f"{tuple(residual_mean_all.shape)} "
            f"v_shape="
            f"{tuple(residual_mean_v.shape)} "
            f"channel_slice=39:78 "
            f"mode="
            f"{obj.get('stats_mode', 'unknown')} "
            f"source="
            f"{obj.get('stats_source', 'unknown')} "
            f"v_mean_abs="
            f"{residual_mean_v.abs().mean().item():.4e} "
            f"v_std_mean="
            f"{residual_std_v.mean().item():.4e} "
            f"v_std_min/max="
            f"{residual_std_v.min().item():.4e}/"
            f"{residual_std_v.max().item():.4e}",
            flush=True,
        )

    return residual_stats


def denormalize_residual_norm(
    residual_norm,
    residual_stats,
):
    """
    V residual_norm -> V residual_raw physical。

    支持:
        [B,T,39,H,W]
        [M,B,T,39,H,W]
    """
    mean = residual_stats[
        "mean_5d"
    ].to(
        device=residual_norm.device,
        dtype=residual_norm.dtype,
    )

    std = residual_stats[
        "std_5d"
    ].to(
        device=residual_norm.device,
        dtype=residual_norm.dtype,
    )

    if residual_norm.ndim == 5:
        if residual_norm.size(2) != 39:
            raise ValueError(
                "V residual_norm channel must be 39, "
                f"got {tuple(residual_norm.shape)}"
            )

        return residual_norm * std + mean

    if residual_norm.ndim == 6:
        if residual_norm.size(3) != 39:
            raise ValueError(
                "V residual_norm member channel "
                f"must be 39, got "
                f"{tuple(residual_norm.shape)}"
            )

        return (
            residual_norm
            * std.unsqueeze(0)
            + mean.unsqueeze(0)
        )

    raise ValueError(
        "V residual_norm should be 5D or 6D, "
        f"got {tuple(residual_norm.shape)}"
    )


def normalize_residual_raw(
    residual_raw,
    residual_stats,
):
    """
    V residual_raw physical -> V residual_norm。

    输入:
        [B,T,39,H,W]
    """
    if (
        residual_raw.ndim != 5
        or residual_raw.size(2) != 39
    ):
        raise ValueError(
            "V residual_raw should be "
            "[B,T,39,H,W], "
            f"got {tuple(residual_raw.shape)}"
        )

    mean = residual_stats[
        "mean_5d"
    ].to(
        device=residual_raw.device,
        dtype=residual_raw.dtype,
    )

    std = residual_stats[
        "std_5d"
    ].to(
        device=residual_raw.device,
        dtype=residual_raw.dtype,
    ).clamp_min(1e-6)

    return (
        residual_raw - mean
    ) / std


def anti_normalize_full_field(field_norm, max_min_list):
    """
    old UKT normalized field -> physical field.

    支持:
        [B,T,157,H,W]
    """
    if field_norm.ndim != 5:
        raise ValueError(f"field_norm should be [B,T,157,H,W], got {tuple(field_norm.shape)}")
    if field_norm.size(2) != 157:
        raise ValueError(f"field channel should be 157, got {tuple(field_norm.shape)}")

    mm = max_min_list.detach().float().flatten().to(
        device=field_norm.device,
        dtype=field_norm.dtype,
    )
    if mm.numel() < 10:
        raise RuntimeError(f"max_min_list should contain at least 10 values, got {tuple(max_min_list.shape)}")

    out = field_norm.clone()
    channel_slices = [
        (slice(0, 39), 0, 1),
        (slice(39, 78), 2, 3),
        (slice(78, 117), 4, 5),
        (slice(117, 156), 6, 7),
        (slice(156, 157), 8, 9),
    ]

    for ch_slice, max_i, min_i in channel_slices:
        max_v = mm[max_i].view(1, 1, 1, 1, 1)
        min_v = mm[min_i].view(1, 1, 1, 1, 1)
        out[:, :, ch_slice] = field_norm[:, :, ch_slice] * (max_v - min_v) + min_v

    return out


def anti_normalize_v_field(
    field_norm,
    max_min_list,
):
    """
    只反归一化V通道39:78。

    输入:
        field_norm: [B,T,157,H,W]

    输出:
        v_phys: [B,T,39,H,W]
    """
    if field_norm.ndim != 5:
        raise ValueError(
            "field_norm should be "
            "[B,T,157,H,W], "
            f"got {tuple(field_norm.shape)}"
        )

    if int(field_norm.size(2)) != 157:
        raise ValueError(
            "field channel should be 157, "
            f"got {tuple(field_norm.shape)}"
        )

    mm = (
        max_min_list.detach()
        .float()
        .flatten()
        .to(
            device=field_norm.device,
            dtype=field_norm.dtype,
        )
    )

    if mm.numel() < 4:
        raise RuntimeError(
            "max_min_list should contain "
            "at least 4 values, "
            f"got {tuple(max_min_list.shape)}"
        )

    v_max = mm[2].view(
        1, 1, 1, 1, 1
    )
    v_min = mm[3].view(
        1, 1, 1, 1, 1
    )

    return (
        field_norm[:, :, 39:78]
        * (v_max - v_min)
        + v_min
    ).contiguous()


def run_frozen_old_ukt_conditions(old_ukt, x_hist):
    """
    无梯度old UKT预报接口。

    返回：
        y_base: [B,12,157,61,105]
        x_hist: [B,12,157,61,105]

    第二个返回值是原始真实历史，不再计算H_base。
    """
    if tuple(x_hist.shape[1:]) != (
        input_len, 157, 61, 105
    ):
        raise ValueError(
            f"Invalid x_hist: {tuple(x_hist.shape)}"
        )

    old_ukt.eval()

    with torch.no_grad():
        with torch.cuda.amp.autocast(
            enabled=(
                old_ukt_use_amp
                and device.type == "cuda"
            )
        ):
            y_base = old_ukt.forecast_y_base(
                input_tensor=x_hist,
                history_len=input_len,
                forecast_len=output_len,
            )

    if tuple(y_base.shape) != (
        x_hist.size(0), output_len, 157, 61, 105
    ):
        raise RuntimeError(
            f"Invalid online y_base: {tuple(y_base.shape)}"
        )

    if not torch.isfinite(y_base).all():
        raise RuntimeError(
            "Non-finite online y_base"
        )

    return (
        y_base.detach().float(),
        x_hist.detach().float(),
    )

def build_online_residual_target(
    y_true,
    y_base,
    max_min_list,
    residual_stats,
):
    """
    在线构造V-only扩散目标。

    完整157通道x_hist/y_base只作为条件；
    物理场重建和扩散目标只构造39通道V。
    """
    if y_true.shape != y_base.shape:
        raise ValueError(
            "y_true/y_base shape mismatch: "
            f"y_true={tuple(y_true.shape)}, "
            f"y_base={tuple(y_base.shape)}"
        )

    if (
        y_true.ndim != 5
        or int(y_true.size(2)) != 157
    ):
        raise ValueError(
            "y_true/y_base should be "
            "[B,T,157,H,W], "
            f"got {tuple(y_true.shape)}"
        )

    v_true_phys = anti_normalize_v_field(
        field_norm=y_true.float(),
        max_min_list=max_min_list,
    ).float()

    v_base_phys = anti_normalize_v_field(
        field_norm=y_base.float(),
        max_min_list=max_min_list,
    ).float()

    v_residual_raw = (
        v_true_phys - v_base_phys
    )

    v_residual_norm = (
        normalize_residual_raw(
            residual_raw=v_residual_raw,
            residual_stats=residual_stats,
        )
        .float()
    )

    if not torch.isfinite(
        v_residual_raw
    ).all():
        raise RuntimeError(
            "online V residual_raw "
            "contains NaN or Inf"
        )

    if not torch.isfinite(
        v_residual_norm
    ).all():
        raise RuntimeError(
            "online V residual_norm "
            "contains NaN or Inf"
        )

    return {
        "y_base": y_base,
        "v_true_phys": v_true_phys,
        "v_base_phys": v_base_phys,
        "v_residual_raw": (
            v_residual_raw
        ),
        "v_residual_norm": (
            v_residual_norm
        ),

        # 保留训练主循环使用的旧键名。
        # 这两个键均是V-only张量。
        "residual_raw": (
            v_residual_raw
        ),
        "residual_norm": (
            v_residual_norm
        ),
    }
def build_output_mask_from_map(map_tensor: torch.Tensor) -> torch.Tensor:
    """
    根据 soda_map.mat 构建 157 通道海洋掩码。

    返回:
        [157,61,105]

    其中 u/v/temp/salt 使用 39 层 3D mask，ssh 使用第 0 层 2D mask。
    """
    map_tensor = map_tensor.float()
    if map_tensor.ndim != 3 or map_tensor.size(0) < 39:
        raise RuntimeError(f"map_tensor should be [>=39,H,W], got {tuple(map_tensor.shape)}")

    ocean_3d = (map_tensor[:39] != 0).float()
    ocean_2d = (map_tensor[0:1] != 0).float()
    return torch.cat([ocean_3d, ocean_3d, ocean_3d, ocean_3d, ocean_2d], dim=0)


def mask5_from_output_mask(
    output_mask,
    ref_tensor,
):
    """
    根据ref_tensor通道数自动选择完整条件mask或V-only mask。

    output_mask支持:
        [157,H,W]
        [39,H,W]

    ref_tensor支持:
        [B,T,C,H,W]
        [M,B,T,C,H,W]

    返回:
        [1,1,C,H,W]
    """
    if ref_tensor.ndim == 5:
        channel_num = int(
            ref_tensor.size(2)
        )
    elif ref_tensor.ndim == 6:
        channel_num = int(
            ref_tensor.size(3)
        )
    else:
        raise ValueError(
            "ref_tensor should be 5D or 6D, "
            f"got {tuple(ref_tensor.shape)}"
        )

    output_mask = output_mask.to(
        device=ref_tensor.device,
        dtype=ref_tensor.dtype,
    )

    if output_mask.ndim != 3:
        raise ValueError(
            "output_mask should be [C,H,W], "
            f"got {tuple(output_mask.shape)}"
        )

    if channel_num == 157:
        if output_mask.size(0) != 157:
            raise ValueError(
                "157-channel condition tensor "
                "requires 157-channel mask, "
                f"got {tuple(output_mask.shape)}"
            )

        selected_mask = output_mask

    elif channel_num == 39:
        if output_mask.size(0) == 157:
            selected_mask = (
                output_mask[39:78]
            )
        elif output_mask.size(0) == 39:
            selected_mask = output_mask
        else:
            raise ValueError(
                "39-channel V tensor requires "
                "39- or 157-channel mask, "
                f"got {tuple(output_mask.shape)}"
            )

    else:
        raise ValueError(
            "unsupported ref tensor "
            f"channel_num={channel_num}; "
            "expected 157 condition channels "
            "or 39 V residual channels"
        )

    if tuple(
        selected_mask.shape[-2:]
    ) != tuple(
        ref_tensor.shape[-2:]
    ):
        raise ValueError(
            "mask spatial mismatch: "
            f"mask={tuple(selected_mask.shape)}, "
            f"ref={tuple(ref_tensor.shape)}"
        )

    return selected_mask.view(
        1,
        1,
        channel_num,
        ref_tensor.size(-2),
        ref_tensor.size(-1),
    )


def apply_output_mask(
    x,
    output_mask,
):
    """
    对完整条件场或V-only扩散状态使用海陆mask。
    """
    if x.ndim == 5:
        return (
            x
            * mask5_from_output_mask(
                output_mask,
                x,
            )
        )

    if x.ndim == 6:
        mask6 = (
            mask5_from_output_mask(
                output_mask,
                x,
            )
            .unsqueeze(0)
        )

        return x * mask6

    raise ValueError(
        "apply_output_mask expects "
        "5D/6D tensor, "
        f"got {tuple(x.shape)}"
    )


def masked_mean_abs(x, output_mask):
    mask = mask5_from_output_mask(output_mask, x)
    count = mask.expand_as(x).sum().clamp_min(1.0)
    return (x.abs() * mask).sum() / count


def masked_rms(x, output_mask):
    mask = mask5_from_output_mask(output_mask, x)
    count = mask.expand_as(x).sum().clamp_min(1.0)

    return torch.sqrt(
        ((x ** 2) * mask).sum() / count
    ).clamp_min(0.0)


def masked_rmse(a, b, output_mask):
    mask = mask5_from_output_mask(output_mask, a)
    count = mask.expand_as(a).sum().clamp_min(1.0)
    return torch.sqrt((((a - b) ** 2) * mask).sum() / count).clamp_min(0.0)


def masked_mse_loss(a, b, output_mask):
    mask = mask5_from_output_mask(output_mask, a)
    count = mask.expand_as(a).sum().clamp_min(1.0)
    return (((a - b) ** 2) * mask).sum() / count


def land_mean_abs(x, output_mask):
    mask = 1.0 - mask5_from_output_mask(output_mask, x)
    count = mask.expand_as(x).sum().clamp_min(1.0)
    return (x.abs() * mask).sum() / count


def finite_ratio(x):
    return torch.isfinite(x).float().mean()


def sample_id_to_string(sample_id, max_items=4):
    if torch.is_tensor(sample_id):
        values = sample_id.detach().cpu().view(-1).tolist()
    elif isinstance(sample_id, (list, tuple)):
        values = [int(v) for v in sample_id]
    else:
        values = [int(sample_id)]
    values = values[:max_items]
    return ",".join(str(int(v)) for v in values)


def series_to_string(x, precision=3):
    if torch.is_tensor(x):
        values = x.detach().float().cpu().view(-1).tolist()
    else:
        values = list(x)
    return "[" + ", ".join(f"{float(v):.{precision}e}" for v in values) + "]"


def audit_normalization_batch(
    y_true,
    y_base,
    residual_norm,
    residual_stats,
    max_min_list,
    output_mask,
):
    """
    审计V-only残差归一化闭环。

    residual_norm:
        [B,T,39,H,W]
    """
    y_true = y_true.float()
    y_base = y_base.float()
    residual_norm = (
        residual_norm.float()
    )

    v_true_phys = anti_normalize_v_field(
        field_norm=y_true,
        max_min_list=max_min_list,
    )

    v_base_phys = anti_normalize_v_field(
        field_norm=y_base,
        max_min_list=max_min_list,
    )

    residual_raw_from_fields = (
        v_true_phys - v_base_phys
    )

    residual_raw_from_norm = (
        denormalize_residual_norm(
            residual_norm=residual_norm,
            residual_stats=residual_stats,
        )
    )

    residual_norm_roundtrip = (
        normalize_residual_raw(
            residual_raw=(
                residual_raw_from_fields
            ),
            residual_stats=residual_stats,
        )
    )

    v_true_phys_roundtrip = (
        v_base_phys
        + residual_raw_from_norm
    )

    mask = mask5_from_output_mask(
        output_mask,
        residual_norm,
    )

    ocean_count = (
        mask.expand_as(residual_norm)
        .sum()
        .clamp_min(1.0)
    )

    def ocean_mae(a, b):
        return (
            (a - b).abs()
            * mask
        ).sum() / ocean_count

    metrics = {
        "audit_mode": "online_ybase_vonly",

        "norm_raw_mae_all": (
            residual_raw_from_norm
            - residual_raw_from_fields
        ).abs().mean().detach(),

        "norm_raw_mae_ocean": (
            ocean_mae(
                residual_raw_from_norm,
                residual_raw_from_fields,
            )
            .detach()
        ),

        "fields_raw_mae_all": (
            v_true_phys_roundtrip
            - v_true_phys
        ).abs().mean().detach(),

        "fields_raw_mae_ocean": (
            ocean_mae(
                v_true_phys_roundtrip,
                v_true_phys,
            )
            .detach()
        ),

        "raw_norm_mae_all": (
            residual_norm_roundtrip
            - residual_norm
        ).abs().mean().detach(),

        "raw_norm_mae_ocean": (
            ocean_mae(
                residual_norm_roundtrip,
                residual_norm,
            )
            .detach()
        ),

        "finite_y_true": (
            finite_ratio(y_true)
            .detach()
        ),
        "finite_y_base": (
            finite_ratio(y_base)
            .detach()
        ),
        "finite_residual_raw": (
            finite_ratio(
                residual_raw_from_fields
            )
            .detach()
        ),
        "finite_residual_norm": (
            finite_ratio(
                residual_norm
            )
            .detach()
        ),
    }

    return metrics


def compute_ukt_transport_components_from_v_phys(
    v_phys: torch.Tensor,
    h_diff_tensor: torch.Tensor,
    depth_band_edges,
) -> torch.Tensor:
    """
    把V物理残差投影到UKT transport空间。

    输入:
        v_phys: [B,T,39,H,W]
        depth_band_edges:
            UKT 28个垂向积分层区间的连续边界，
            例如[0,7,14,21,28]。

    输出:
        transport_components: [B,T,1+N_band]

        component 0:
            total UKT transport

        component 1..N_band:
            连续depth-band partial transports

    total严格等于所有partial transport之和。
    不进行clip/clamp/rescale。
    """
    if v_phys.ndim != 5:
        raise ValueError(
            "v_phys should be [B,T,39,H,W], "
            f"got {tuple(v_phys.shape)}"
        )

    edges = [
        int(value)
        for value in depth_band_edges
    ]

    if (
        len(edges) < 2
        or edges[0] != 0
        or edges[-1] != 28
        or any(
            right <= left
            for left, right in zip(
                edges[:-1],
                edges[1:],
            )
        )
    ):
        raise ValueError(
            "depth_band_edges must start at 0, end at 28 "
            "and be strictly increasing, "
            f"got {edges}"
        )

    v_temp = (
        v_phys[:, :, :, 37, 21:26]
        + v_phys[:, :, :, 38, 21:26]
    ) / 2.0

    v_region = (
        v_temp[:, :, :, :-1]
        + v_temp[:, :, :, 1:]
    ) / 2.0

    v_layer = (
        v_region[:, :, :28, :]
        + v_region[:, :, 1:29, :]
    ) / 2.0

    h = h_diff_tensor[:28].view(
        1,
        1,
        28,
        1,
    ).to(
        device=v_phys.device,
        dtype=v_phys.dtype,
    )

    transport_cell = (
        v_layer
        * h
        * 13000.0
        * 4.0
    )

    partial_transport_list = []

    for start_idx, end_idx in zip(
        edges[:-1],
        edges[1:],
    ):
        partial_transport_list.append(
            transport_cell[
                :,
                :,
                start_idx:end_idx,
                :,
            ].sum(dim=(2, 3))
        )

    partial_transport = torch.stack(
        partial_transport_list,
        dim=2,
    )

    # 直接由partial transports求和得到total，
    # 保证total与各depth-band之和使用同一数值路径。
    total_transport = (
        partial_transport.sum(dim=2)
    )

    transport_components = torch.cat(
        [
            total_transport.unsqueeze(2),
            partial_transport,
        ],
        dim=2,
    )

    if not torch.isfinite(
        transport_components
    ).all():
        raise RuntimeError(
            "UKT transport components contain NaN/Inf."
        )

    return transport_components


def compute_ukt_from_v_phys(
    v_phys: torch.Tensor,
    h_diff_tensor: torch.Tensor,
) -> torch.Tensor:
    """
    v_phys: [B,T,39,H,W]
    return: [B,T]

    保持旧total UKT接口不变。
    """
    components = (
        compute_ukt_transport_components_from_v_phys(
            v_phys=v_phys,
            h_diff_tensor=h_diff_tensor,
            depth_band_edges=[0, 28],
        )
    )

    return components[:, :, 0]


@torch.no_grad()
def compute_transport_covariance_cancellation_diagnostic(
    residual_raw_members,
    h_diff_tensor,
    depth_band_edges,
):
    """
    V17 selftest-only transport covariance / cancellation诊断。

    输入:
        residual_raw_members:
            [M,B,T,39,H,W]
            ensemble成员生成的V物理残差。

    输出:
        每个sample、每个lead上的：
            band_variance_sum:
                各depth-band自身ensemble variance之和。

            cross_covariance_sum:
                所有cross-band covariance对total transport
                variance的净贡献，即2*sum_{i<j}Cov(i,j)。

            total_variance_from_bands:
                band_variance_sum + cross_covariance_sum。

            total_variance_direct:
                直接对total UKT residual成员计算的ensemble variance。

    解释:
        cross_covariance_sum < 0:
            不同depth-band的随机扰动存在净抵消。

        cross_covariance_sum > 0:
            不同depth-band更倾向同向协同变化。

    该函数只做诊断，不参与loss、不修改生成结果，
    不做clip/clamp/post-hoc rescale。
    """
    if residual_raw_members.ndim != 6:
        raise ValueError(
            "residual_raw_members should be "
            "[M,B,T,39,H,W], "
            f"got {tuple(residual_raw_members.shape)}"
        )

    member_num = int(
        residual_raw_members.size(0)
    )

    batch_num = int(
        residual_raw_members.size(1)
    )

    lead_num = int(
        residual_raw_members.size(2)
    )

    if int(
        residual_raw_members.size(3)
    ) != 39:
        raise ValueError(
            "transport covariance diagnostic requires "
            "39-channel V residual members, "
            f"got {tuple(residual_raw_members.shape)}"
        )

    if member_num <= 1:
        raise ValueError(
            "transport covariance diagnostic requires "
            f"member_num > 1, got {member_num}"
        )

    transport_components = (
        compute_ukt_transport_components_from_v_phys(
            v_phys=residual_raw_members.reshape(
                member_num * batch_num,
                lead_num,
                39,
                int(residual_raw_members.size(4)),
                int(residual_raw_members.size(5)),
            ),
            h_diff_tensor=h_diff_tensor,
            depth_band_edges=depth_band_edges,
        )
        .view(
            member_num,
            batch_num,
            lead_num,
            -1,
        )
    )

    partial_transport = (
        transport_components[
            :,
            :,
            :,
            1:,
        ]
    )

    partial_centered = (
        partial_transport
        - partial_transport.mean(
            dim=0,
            keepdim=True,
        )
    )

    covariance = torch.einsum(
        "mbti,mbtj->btij",
        partial_centered,
        partial_centered,
    ) / float(
        member_num - 1
    )

    band_variance_sum = (
        torch.diagonal(
            covariance,
            dim1=-2,
            dim2=-1,
        )
        .sum(dim=-1)
    )

    total_variance_from_bands = (
        covariance.sum(
            dim=(-1, -2)
        )
    )

    cross_covariance_sum = (
        total_variance_from_bands
        - band_variance_sum
    )

    total_variance_direct = (
        transport_components[
            :,
            :,
            :,
            0,
        ]
        .var(
            dim=0,
            unbiased=True,
        )
    )

    consistency_abs_error = (
        total_variance_from_bands
        - total_variance_direct
    ).abs()

    return {
        "band_variance_sum": (
            band_variance_sum
        ),
        "cross_covariance_sum": (
            cross_covariance_sum
        ),
        "total_variance_from_bands": (
            total_variance_from_bands
        ),
        "total_variance_direct": (
            total_variance_direct
        ),
        "consistency_abs_error": (
            consistency_abs_error
        ),
    }


@torch.no_grad()
def compute_online_delta_flow_distribution_stats(
    dataset,
    old_ukt,
    max_min_list,
    h_diff_tensor,
    output_mask,
    batch_size_local,
    split_name,
    compute_quantiles,
    depth_band_edges,
):
    """
    在线统计真实UKT correction及其depth-band组成。

    transport_components:
        component 0 = total UKT delta-flow
        component 1..K = depth-band partial transports

    train split的逐lead/逐component std用于V16 transport auxiliary尺度统一；
    valid/test只做诊断，不进入训练或checkpoint选择。
    """
    split_name = str(split_name)

    edges = [
        int(value)
        for value in depth_band_edges
    ]

    component_names = [
        "total",
        *[
            f"depth_{start_idx}_{end_idx - 1}"
            for start_idx, end_idx in zip(
                edges[:-1],
                edges[1:],
            )
        ],
    ]

    component_count = len(
        component_names
    )

    if int(batch_size_local) <= 0:
        raise ValueError(
            f"batch_size_local must be > 0, got {batch_size_local}"
        )

    sampler = None
    if distributed:
        sampler = NoPaddingDistributedEvalSampler(
            dataset=dataset,
            num_replicas=world_size,
            rank=rank,
        )

    loader = DataLoader(
        dataset,
        batch_size=int(batch_size_local),
        shuffle=False,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    local_chunks = []

    pbar = tqdm(
        loader,
        disable=not is_main_process(),
        desc=f"flow stats {split_name}",
    )

    for x_hist, y_true, _sample_id, _dataset_profile in pbar:
        x_hist = x_hist.to(
            device,
            non_blocking=True,
        ).float()

        y_true = y_true.to(
            device,
            non_blocking=True,
        ).float()

        y_base, _ = run_frozen_old_ukt_conditions(
            old_ukt=old_ukt,
            x_hist=x_hist,
        )

        v_true_phys = anti_normalize_v_field(
            y_true,
            max_min_list,
        ).float()

        v_base_phys = anti_normalize_v_field(
            y_base,
            max_min_list,
        ).float()

        v_residual_raw = (
            v_true_phys - v_base_phys
        )

        v_residual_raw = (
            v_residual_raw
            * mask5_from_output_mask(
                output_mask,
                v_residual_raw,
            )
        )

        transport_components = (
            compute_ukt_transport_components_from_v_phys(
                v_phys=v_residual_raw,
                h_diff_tensor=h_diff_tensor,
                depth_band_edges=edges,
            )
            .float()
        )

        if not torch.isfinite(
            transport_components
        ).all():
            raise RuntimeError(
                f"{split_name} transport components contain NaN/Inf."
            )

        local_chunks.append(
            transport_components.detach().cpu()
        )

    if is_main_process():
        pbar.close()

    if local_chunks:
        local_array = (
            torch.cat(local_chunks, dim=0)
            .numpy()
            .astype(np.float64, copy=False)
        )
    else:
        local_array = np.empty(
            (
                0,
                output_len,
                component_count,
            ),
            dtype=np.float64,
        )

    if is_dist_avail_and_initialized():
        gathered = [
            None
            for _ in range(world_size)
        ]

        dist.all_gather_object(
            gathered,
            local_array,
        )

        transport_all = np.concatenate(
            gathered,
            axis=0,
        )
    else:
        transport_all = local_array

    if (
        transport_all.ndim != 3
        or transport_all.shape[1] != output_len
        or transport_all.shape[2] != component_count
        or transport_all.shape[0] <= 1
    ):
        raise RuntimeError(
            f"{split_name} transport stats shape invalid: "
            f"{transport_all.shape}"
        )

    component_mean_np = (
        transport_all.mean(axis=0)
    )

    component_std_np = (
        transport_all.std(
            axis=0,
            ddof=0,
        )
    )

    component_invalid = (
        (~np.isfinite(component_std_np))
        | (component_std_np <= 0.0)
    )

    if np.any(component_invalid):
        invalid_index = np.argwhere(
            component_invalid
        ).tolist()

        raise RuntimeError(
            f"{split_name} transport component std must be finite "
            "and strictly positive, "
            f"invalid_indices={invalid_index}"
        )

    # component 0继续保持旧版total delta-flow定义，
    # 这样旧diagnostics、日志和后处理仍然兼容。
    delta_flow_all = (
        transport_all[:, :, 0]
    )

    mean_np = (
        delta_flow_all.mean(axis=0)
    )

    std_np = (
        delta_flow_all.std(
            axis=0,
            ddof=0,
        )
    )

    rms_np = np.sqrt(
        (delta_flow_all ** 2).mean(
            axis=0
        )
    )

    mean_abs_np = np.abs(
        delta_flow_all
    ).mean(axis=0)

    quantiles_1d = None
    quantiles_all = None

    if compute_quantiles:
        abs_delta = np.abs(
            delta_flow_all
        )

        quantiles_1d = {
            "p50": torch.from_numpy(
                np.quantile(
                    abs_delta,
                    0.50,
                    axis=0,
                )
            ).float(),

            "p90": torch.from_numpy(
                np.quantile(
                    abs_delta,
                    0.90,
                    axis=0,
                )
            ).float(),

            "p95": torch.from_numpy(
                np.quantile(
                    abs_delta,
                    0.95,
                    axis=0,
                )
            ).float(),
        }

        abs_flat = (
            abs_delta.reshape(-1)
        )

        quantiles_all = {
            "p50": float(
                np.quantile(
                    abs_flat,
                    0.50,
                )
            ),
            "p90": float(
                np.quantile(
                    abs_flat,
                    0.90,
                )
            ),
            "p95": float(
                np.quantile(
                    abs_flat,
                    0.95,
                )
            ),
        }

    stats = {
        "split": split_name,

        "sample_count": int(
            delta_flow_all.shape[0]
        ),

        # -----------------------------------------------------
        # 保留原total Flow统计字段，兼容旧diagnostics。
        # -----------------------------------------------------
        "mean_1d": (
            torch.from_numpy(
                mean_np
            )
            .float()
            .to(device)
        ),

        "std_1d": (
            torch.from_numpy(
                std_np
            )
            .float()
            .to(device)
        ),

        "rms_1d": (
            torch.from_numpy(
                rms_np
            )
            .float()
            .to(device)
        ),

        "mean_abs_1d": (
            torch.from_numpy(
                mean_abs_np
            )
            .float()
            .to(device)
        ),

        "mean_2d": (
            torch.from_numpy(
                mean_np
            )
            .float()
            .view(
                1,
                output_len,
            )
            .to(device)
        ),

        "std_2d": (
            torch.from_numpy(
                std_np
            )
            .float()
            .view(
                1,
                output_len,
            )
            .to(device)
        ),

        # -----------------------------------------------------
        # V16新增total + partial transport统计。
        # shape = [1,T,K]
        # -----------------------------------------------------
        "transport_component_names": list(
            component_names
        ),

        "transport_depth_band_edges": list(
            edges
        ),

        "transport_component_mean_3d": (
            torch.from_numpy(
                component_mean_np
            )
            .float()
            .unsqueeze(0)
            .to(device)
        ),

        "transport_component_std_3d": (
            torch.from_numpy(
                component_std_np
            )
            .float()
            .unsqueeze(0)
            .to(device)
        ),

        "abs_quantiles_1d": (
            quantiles_1d
        ),

        "abs_quantiles_all": (
            quantiles_all
        ),

        "definition": (
            "online_frozen_old_ukt_"
            "total_and_depth_band_transport_residual"
        ),
    }

    if is_main_process():
        print(
            "[delta_flow_distribution] "
            f"split={split_name} "
            f"samples={stats['sample_count']} "
            f"mean={mean_np.tolist()} "
            f"std={std_np.tolist()} "
            f"rms={rms_np.tolist()} "
            f"abs_mean={mean_abs_np.tolist()}",
            flush=True,
        )

        print(
            "[transport_component_distribution] "
            f"split={split_name} "
            f"names={component_names} "
            f"depth_edges={edges} "
            f"std_by_lead_component="
            f"{component_std_np.tolist()}",
            flush=True,
        )

        if quantiles_all is not None:
            print(
                "[delta_flow_distribution_quantile] "
                f"split={split_name} "
                f"abs_all_p50/p90/p95="
                f"{quantiles_all['p50']:.6e}/"
                f"{quantiles_all['p90']:.6e}/"
                f"{quantiles_all['p95']:.6e} "
                f"lead_p50={quantiles_1d['p50'].tolist()} "
                f"lead_p90={quantiles_1d['p90'].tolist()} "
                f"lead_p95={quantiles_1d['p95'].tolist()}",
                flush=True,
            )

    return stats


def calc_ukt_flow_from_phys_field(field_phys, h_diff_tensor, map_tensor):
    """
    field_phys: [B,T,157,H,W]
    """
    v_phys = field_phys[:, :, 39:78].float()
    v_mask = (map_tensor[:39] != 0).float().to(
        device=v_phys.device,
        dtype=v_phys.dtype,
    )
    v_phys = v_phys * v_mask.unsqueeze(0).unsqueeze(0)
    return compute_ukt_from_v_phys(v_phys, h_diff_tensor)


def compute_old_ukt_flow12_loss(
    y_base, y_true, max_min_list, output_mask, h_diff_tensor,
    lead_weights,
):
    """Old UKT未来12步UKT Flow监督；按独立逐Lead权重计算Sv SmoothL1。"""
    if y_base.shape != y_true.shape or y_base.shape[1:3] != (12, 157):
        raise ValueError(
            f"Old UKT Flow12 expects equal [B,12,157,H,W], "
            f"got {tuple(y_base.shape)} and {tuple(y_true.shape)}"
        )

    v_pred = anti_normalize_v_field(y_base.float(), max_min_list)
    v_true = anti_normalize_v_field(y_true.float(), max_min_list)

    v_mask = mask5_from_output_mask(output_mask, v_pred)

    flow_pred = compute_ukt_from_v_phys(
        v_pred * v_mask, h_diff_tensor,
    )
    flow_true = compute_ukt_from_v_phys(
        v_true * v_mask, h_diff_tensor,
    )

    flow_error = flow_pred - flow_true
    flow_error_sv = flow_error / 1.0e6
    weights = torch.as_tensor(
        lead_weights, dtype=flow_error_sv.dtype, device=flow_error_sv.device,
    )
    if tuple(weights.shape) != (12,) or not torch.isfinite(weights).all():
        raise ValueError("Direct Flow12 lead weights must be finite [12]")
    if not torch.all(weights > 0) or not torch.allclose(
        weights.mean(), weights.new_tensor(1.0), atol=1e-6, rtol=0.0,
    ):
        raise ValueError("Direct Flow12 lead weights must be positive and mean=1")

    loss_by_sample_lead = F.smooth_l1_loss(
        flow_error_sv,
        torch.zeros_like(flow_error_sv),
        beta=1.0,
        reduction="none",
    )
    flow_loss = (loss_by_sample_lead * weights.view(1, 12)).mean()

    return {
        "loss": flow_loss,
        "mae_m3s": flow_error.abs().mean().detach(),
        "bias_m3s": flow_error.mean().detach(),
        "mae_lead_m3s": flow_error.abs().mean(dim=0).detach(),
    }


def masked_old_v12_mse(y_base, y_true, output_mask):
    """仅监督未来12帧V场，采用old UKT原有归一化坐标。"""
    v_pred = y_base[:, :, 39:78].float()
    v_true = y_true[:, :, 39:78].float()
    v_mask = mask5_from_output_mask(output_mask, v_pred).float()
    weight = v_mask.expand_as(v_pred)
    return (
        ((v_pred - v_true).square() * weight).sum()
        / weight.sum().clamp_min(1.0)
    )


@torch.no_grad()
def initial_old_v12_reference(
    old_ukt, train_dataset, output_mask, batch_size_local,
):
    """在rnn2更新前，以完整Train计算固定V12-MSE参考尺度。"""
    sampler = (
        NoPaddingDistributedEvalSampler(train_dataset, world_size, rank)
        if distributed else None
    )
    loader = DataLoader(
        train_dataset, sampler=sampler, shuffle=False,
        batch_size=batch_size_local, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), drop_last=False,
    )
    old_ukt.eval()
    stats = torch.zeros(2, dtype=torch.float64, device=device)
    for x_hist, y_true, _, _ in loader:
        x_hist = x_hist.to(device=device, dtype=torch.float32, non_blocking=True)
        y_true = y_true.to(device=device, dtype=torch.float32, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=False):
            _, y_base, _ = old_ukt.forecast_joint_all(
                x_hist, history_len=input_len, forecast_len=output_len,
            )
            mask = mask5_from_output_mask(output_mask, y_base[:, :, 39:78])
            weight = mask.expand_as(y_base[:, :, 39:78])
            squared_error = (
                y_base[:, :, 39:78].float() - y_true[:, :, 39:78].float()
            ).square()
            stats[0] += (squared_error * weight).sum().double()
            stats[1] += weight.sum().double()
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    scale = float((stats[0] / stats[1].clamp_min(1.0)).item())
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError(f"Invalid initial Train V12 MSE scale: {scale}")
    return scale


def _mean_abs_with_mask_5d(x, mask5):
    count = mask5.expand_as(x).sum().clamp_min(1.0)
    return (x.abs() * mask5).sum() / count


def _extract_v_5d(
    field_or_v,
):
    """
    支持:
        完整场 [B,T,157,H,W]
        V场   [B,T,39,H,W]
    """
    if field_or_v.ndim != 5:
        raise ValueError(
            "field_or_v should be "
            "[B,T,C,H,W], "
            f"got {tuple(field_or_v.shape)}"
        )

    channel_num = int(
        field_or_v.size(2)
    )

    if channel_num == 157:
        return field_or_v[
            :,
            :,
            39:78,
        ]

    if channel_num == 39:
        return field_or_v

    raise ValueError(
        "field_or_v channel must be "
        "157 or 39, "
        f"got {channel_num}"
    )

def _v_mask5(
    output_mask,
    ref_tensor,
):
    if ref_tensor.ndim != 5:
        raise ValueError(
            "ref_tensor should be "
            "[B,T,C,H,W], "
            f"got {tuple(ref_tensor.shape)}"
        )

    output_mask = output_mask.to(
        device=ref_tensor.device,
        dtype=ref_tensor.dtype,
    )

    if output_mask.size(0) == 157:
        v_mask = output_mask[39:78]
    elif output_mask.size(0) == 39:
        v_mask = output_mask
    else:
        raise ValueError(
            "output_mask channel must be "
            "157 or 39, "
            f"got {tuple(output_mask.shape)}"
        )

    return v_mask.view(
        1,
        1,
        39,
        ref_tensor.size(-2),
        ref_tensor.size(-1),
    )


def _v_mask6(output_mask, ref_tensor):
    return output_mask[39:78].to(
        device=ref_tensor.device,
        dtype=ref_tensor.dtype,
    ).view(1, 1, 1, 39, 61, 105)


def _masked_v_mae_5d(
    a,
    b,
    output_mask,
):
    v_a = _extract_v_5d(a)
    v_b = _extract_v_5d(b)

    if v_a.shape != v_b.shape:
        raise ValueError(
            "V tensor shape mismatch: "
            f"a={tuple(v_a.shape)}, "
            f"b={tuple(v_b.shape)}"
        )

    mask = _v_mask5(
        output_mask,
        v_a,
    )

    return _mean_abs_with_mask_5d(
        v_a - v_b,
        mask,
    )


def _ukt_flow_cell_v_5d(field_phys):
    """
    提取真正参与UKT flow积分的局部V单元。

    输入:
        field_phys: [B,T,157,H,W]

    输出:
        [B,T,28,4]

    处理过程与compute_ukt_from_v_phys保持一致:
        纬度37/38平均
        经度21:26相邻平均
        垂向前29层相邻平均
    """
    if field_phys.ndim != 5:
        raise ValueError(
            f"field_phys should be [B,T,157,H,W], "
            f"got {tuple(field_phys.shape)}"
        )

    v = _extract_v_5d(
        field_phys
    )

    v_lat = (
        v[:, :, :, 37, 21:26]
        + v[:, :, :, 38, 21:26]
    ) / 2.0

    v_lon = (
        v_lat[:, :, :, :-1]
        + v_lat[:, :, :, 1:]
    ) / 2.0

    v_layer = (
        v_lon[:, :, :28, :]
        + v_lon[:, :, 1:29, :]
    ) / 2.0

    return v_layer


def _ukt_section_v_mae_5d(
    a,
    b,
    h_diff_tensor,
):
    """
    在真正参与flow积分的28×4单元上计算深度加权MAE。
    """
    err = (
        _ukt_flow_cell_v_5d(a)
        - _ukt_flow_cell_v_5d(b)
    ).abs()

    depth_weight = h_diff_tensor[:28].abs().to(
        device=err.device,
        dtype=err.dtype,
    )

    depth_weight = depth_weight / (
        depth_weight.mean().clamp_min(1e-12)
    )

    depth_weight = depth_weight.view(
        1,
        1,
        28,
        1,
    )

    return (err * depth_weight).mean()


def _mean_abs_with_mask_per_sample_5d(x, mask5):
    """对每个 batch 样本分别计算 masked/weighted MAE，返回 [B]。"""
    if x.ndim != 5:
        raise ValueError(
            f"x should be [B,T,C,H,W], got {tuple(x.shape)}"
        )

    mask = mask5.expand_as(x)

    numerator = (
        x.abs() * mask
    ).flatten(1).sum(dim=1)

    denominator = (
        mask.flatten(1)
        .sum(dim=1)
        .clamp_min(1.0)
    )

    return numerator / denominator


def _build_ukt_sensitive_structure_weight_mask(
    ocean_mask5,
    ref_tensor,
    region_boost,
):
    """
    构建V23 structure loss使用的空间权重。

    基础:
        所有ocean V residual位置权重=1。

    UKT-sensitive emphasis:
        当前UKT transport实际直接使用的空间/垂向支撑区域：
            V depth index = 0:28
            H index = 37, 38
            W index = 21:25

        该区域权重：
            1 + region_boost

        其余ocean V位置，包括更深的V depth 29:38，
        仍保留基础structure监督权重1，
        但不施加额外UKT-sensitive boost。

    这里只改变structure loss中的监督权重，
    不修改模型输入、预测场、物理residual或采样结果。
    """
    if ref_tensor.ndim != 5:
        raise ValueError(
            "ref_tensor should be [B,T,C,H,W], "
            f"got {tuple(ref_tensor.shape)}"
        )

    if int(ref_tensor.size(2)) != 39:
        raise ValueError(
            "V23 structure loss requires 39-channel V residual, "
            f"got {tuple(ref_tensor.shape)}"
        )

    region_boost = float(
        region_boost
    )

    if (
        not np.isfinite(region_boost)
        or region_boost < 0.0
    ):
        raise ValueError(
            "region_boost must be finite and >= 0, "
            f"got {region_boost}"
        )

    ocean_mask = (
        ocean_mask5.to(
            device=ref_tensor.device,
            dtype=ref_tensor.dtype,
        )
        .expand_as(ref_tensor)
    )

    sensitive_mask = torch.zeros_like(
        ref_tensor
    )

    sensitive_mask[
        :,
        :,
        :29,
        37:39,
        21:26,
    ] = 1.0

    sensitive_mask = (
        sensitive_mask
        * ocean_mask
    )

    structure_weight = (
        ocean_mask
        * (
            1.0
            + region_boost
            * sensitive_mask
        )
    )

    return structure_weight


def _masked_spatial_average_pool_5d(
    x,
    ocean_mask5,
    pool_size,
):
    """
    只对空间H/W做masked average pooling。

    输入:
        x: [B,T,C,H,W]

    对每个coarse cell计算：
        sum(x * ocean_mask)
        -------------------
        sum(ocean_mask)

    因此不会让陆地零值稀释海洋residual。

    返回:
        pooled_x
        pooled_valid_mask
    """
    if x.ndim != 5:
        raise ValueError(
            f"x should be [B,T,C,H,W], got {tuple(x.shape)}"
        )

    pool_size = int(
        pool_size
    )

    if pool_size <= 0:
        raise ValueError(
            f"pool_size must be > 0, got {pool_size}"
        )

    ocean_mask = (
        ocean_mask5.to(
            device=x.device,
            dtype=x.dtype,
        )
        .expand_as(x)
    )

    if pool_size == 1:
        return (
            x * ocean_mask,
            ocean_mask,
        )

    b, t, c, h, w = x.shape

    x_2d = (
        x * ocean_mask
    ).reshape(
        b * t * c,
        1,
        h,
        w,
    )

    mask_2d = ocean_mask.reshape(
        b * t * c,
        1,
        h,
        w,
    )

    pooled_sum = F.avg_pool2d(
        x_2d,
        kernel_size=pool_size,
        stride=pool_size,
        ceil_mode=True,
        count_include_pad=False,
    )

    pooled_mask_fraction = F.avg_pool2d(
        mask_2d,
        kernel_size=pool_size,
        stride=pool_size,
        ceil_mode=True,
        count_include_pad=False,
    )

    valid_2d = (
        pooled_mask_fraction > 0.0
    ).to(
        dtype=x.dtype
    )

    safe_denominator = torch.where(
        pooled_mask_fraction > 0.0,
        pooled_mask_fraction,
        torch.ones_like(
            pooled_mask_fraction
        ),
    )

    pooled_x = (
        pooled_sum
        / safe_denominator
    ) * valid_2d

    pooled_h = int(
        pooled_x.size(-2)
    )

    pooled_w = int(
        pooled_x.size(-1)
    )

    pooled_x = pooled_x.view(
        b,
        t,
        c,
        pooled_h,
        pooled_w,
    )

    pooled_valid_mask = valid_2d.view(
        b,
        t,
        c,
        pooled_h,
        pooled_w,
    )

    return (
        pooled_x,
        pooled_valid_mask,
    )


def _pool_structure_weight_5d(
    structure_weight5,
    ocean_mask5,
    pool_size,
):
    """
    把full-resolution structure supervision weight
    映射到对应coarse spatial scale。

    对一个coarse ocean cell，取其中海洋点structure weight的平均值。
    因此UKT-sensitive boost在coarse尺度仍被保留，
    但不会把一个局部敏感点无限放大到整个coarse cell。
    """
    if structure_weight5.ndim != 5:
        raise ValueError(
            "structure_weight5 should be [B,T,C,H,W], "
            f"got {tuple(structure_weight5.shape)}"
        )

    pool_size = int(
        pool_size
    )

    ocean_mask = (
        ocean_mask5.to(
            device=structure_weight5.device,
            dtype=structure_weight5.dtype,
        )
        .expand_as(structure_weight5)
    )

    if pool_size == 1:
        return (
            structure_weight5
            * ocean_mask
        )

    b, t, c, h, w = (
        structure_weight5.shape
    )

    weighted_2d = (
        structure_weight5
        * ocean_mask
    ).reshape(
        b * t * c,
        1,
        h,
        w,
    )

    mask_2d = ocean_mask.reshape(
        b * t * c,
        1,
        h,
        w,
    )

    pooled_weight_sum = F.avg_pool2d(
        weighted_2d,
        kernel_size=pool_size,
        stride=pool_size,
        ceil_mode=True,
        count_include_pad=False,
    )

    pooled_mask_fraction = F.avg_pool2d(
        mask_2d,
        kernel_size=pool_size,
        stride=pool_size,
        ceil_mode=True,
        count_include_pad=False,
    )

    valid_2d = (
        pooled_mask_fraction > 0.0
    ).to(
        dtype=structure_weight5.dtype
    )

    safe_denominator = torch.where(
        pooled_mask_fraction > 0.0,
        pooled_mask_fraction,
        torch.ones_like(
            pooled_mask_fraction
        ),
    )

    pooled_weight = (
        pooled_weight_sum
        / safe_denominator
    ) * valid_2d

    return pooled_weight.view(
        b,
        t,
        c,
        int(pooled_weight.size(-2)),
        int(pooled_weight.size(-1)),
    )


def compute_multiscale_signed_v_structure_loss(
    residual_raw_pred,
    residual_raw_true,
    ocean_mask5,
    scale_weights,
    ukt_region_boost,
):
    """
    V23 multi-scale signed physical V-residual reconstruction loss。

    三个空间尺度固定为：
        scale 0: full resolution
        scale 1: 2x2 masked spatial average
        scale 2: 4x4 masked spatial average

    每个尺度都直接比较：
        signed DeltaV_pred
        vs
        signed DeltaV_true

    不对residual取绝对值后再比较，
    因此正负方向、幅度和空间结构全部保留。

    返回:
        loss_per_sample: [B]
        loss_scale_full_per_sample: [B]
        loss_scale_2x_per_sample: [B]
        loss_scale_4x_per_sample: [B]
    """
    if residual_raw_pred.shape != residual_raw_true.shape:
        raise ValueError(
            "structure pred/true shape mismatch: "
            f"pred={tuple(residual_raw_pred.shape)}, "
            f"true={tuple(residual_raw_true.shape)}"
        )

    if (
        residual_raw_pred.ndim != 5
        or int(residual_raw_pred.size(2)) != 39
    ):
        raise ValueError(
            "V23 structure loss requires "
            "[B,T,39,H,W], "
            f"got {tuple(residual_raw_pred.shape)}"
        )

    scale_weights = [
        float(value)
        for value in scale_weights
    ]

    if len(scale_weights) != 3:
        raise ValueError(
            "scale_weights must contain exactly 3 values, "
            f"got {scale_weights}"
        )

    structure_weight_full = (
        _build_ukt_sensitive_structure_weight_mask(
            ocean_mask5=ocean_mask5,
            ref_tensor=residual_raw_pred,
            region_boost=ukt_region_boost,
        )
    )

    scale_loss_list = []

    for pool_size in [
        1,
        2,
        4,
    ]:
        pred_scale, valid_scale = (
            _masked_spatial_average_pool_5d(
                x=residual_raw_pred,
                ocean_mask5=ocean_mask5,
                pool_size=pool_size,
            )
        )

        true_scale, _ = (
            _masked_spatial_average_pool_5d(
                x=residual_raw_true,
                ocean_mask5=ocean_mask5,
                pool_size=pool_size,
            )
        )

        structure_weight_scale = (
            _pool_structure_weight_5d(
                structure_weight5=structure_weight_full,
                ocean_mask5=ocean_mask5,
                pool_size=pool_size,
            )
        )

        structure_weight_scale = (
            structure_weight_scale
            * valid_scale
        )

        scale_loss_per_sample = (
            _mean_abs_with_mask_per_sample_5d(
                pred_scale - true_scale,
                structure_weight_scale,
            )
        )

        scale_loss_list.append(
            scale_loss_per_sample
        )

    scale_loss_tensor = torch.stack(
        scale_loss_list,
        dim=1,
    )

    scale_weight_tensor = torch.as_tensor(
        scale_weights,
        device=scale_loss_tensor.device,
        dtype=scale_loss_tensor.dtype,
    ).view(
        1,
        3,
    )

    loss_per_sample = (
        scale_loss_tensor
        * scale_weight_tensor
    ).sum(
        dim=1
    )

    return {
        "loss_per_sample": (
            loss_per_sample
        ),
        "loss_scale_full_per_sample": (
            scale_loss_tensor[:, 0]
        ),
        "loss_scale_2x_per_sample": (
            scale_loss_tensor[:, 1]
        ),
        "loss_scale_4x_per_sample": (
            scale_loss_tensor[:, 2]
        ),
    }


def _mean_square_with_mask_per_sample_5d(
    x,
    mask5,
):
    """对每个batch样本分别计算masked/weighted MSE，返回[B]。"""
    if x.ndim != 5:
        raise ValueError(
            f"x should be [B,T,C,H,W], got {tuple(x.shape)}"
        )

    mask = mask5.expand_as(x)
    numerator = (
        (x ** 2) * mask
    ).flatten(1).sum(dim=1)

    denominator = (
        mask.flatten(1)
        .sum(dim=1)
        .clamp_min(1.0)
    )

    return numerator / denominator




def _masked_mean_abs_per_sample_5d(x, output_mask):
    mask = mask5_from_output_mask(output_mask, x)
    return _mean_abs_with_mask_per_sample_5d(x, mask)


def _masked_v_mae_per_sample_5d(
    a,
    b,
    output_mask,
):
    v_a = _extract_v_5d(a)
    v_b = _extract_v_5d(b)

    if v_a.shape != v_b.shape:
        raise ValueError(
            "V tensor shape mismatch: "
            f"a={tuple(v_a.shape)}, "
            f"b={tuple(v_b.shape)}"
        )

    mask = _v_mask5(
        output_mask,
        v_a,
    )

    return (
        _mean_abs_with_mask_per_sample_5d(
            v_a - v_b,
            mask,
        )
    )



def _ukt_section_v_mae_per_sample_5d(
    a,
    b,
    h_diff_tensor,
):
    """
    对每个样本分别计算与UKT flow积分一致的断面V误差。
    返回:
        [B]
    """
    err = (
        _ukt_flow_cell_v_5d(a)
        - _ukt_flow_cell_v_5d(b)
    ).abs()

    depth_weight = h_diff_tensor[:28].abs().to(
        device=err.device,
        dtype=err.dtype,
    )

    depth_weight = depth_weight / (
        depth_weight.mean().clamp_min(1e-12)
    )

    depth_weight = depth_weight.view(
        1,
        1,
        28,
        1,
    )

    weighted_err = err * depth_weight

    return weighted_err.flatten(1).mean(dim=1)

def _safe_ratio(num, den, min_den=1e-12):
    return num / den.detach().abs().clamp_min(float(min_den))



# =============================================================================
# 5. Save path / reduce / logging
# =============================================================================

results_path = f"UKT_KuroshioDiff_train/{MODEL_VERSION}"
if resume:
    if resume_save_dir != "":
        save_path = resume_save_dir
        if not save_path.endswith(os.sep):
            save_path = save_path + os.sep
    else:
        save_path = os.path.dirname(os.path.abspath(resume_ckpt)) + os.sep

    save_path_base = os.path.dirname(save_path.rstrip(os.sep)) + os.sep
    datetime_str = os.path.basename(save_path.rstrip(os.sep))

else:
    if distributed:
        datetime_obj = [datetime.now().strftime("%Y-%m-%d-%H%M%S") if is_main_process() else ""]
        dist.broadcast_object_list(datetime_obj, src=0)
        datetime_str = datetime_obj[0]
    else:
        datetime_str = datetime.now().strftime("%Y-%m-%d-%H%M%S")

    datetime_str = f"{datetime_str}_{code_version}"
    save_path_base = f"./exp_save/results/{results_path}/{input_len}-{output_len}/"
    save_path = f"{save_path_base}{datetime_str}/"

if make_save_dir and is_main_process():
    os.makedirs(save_path_base, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)
    if resume:
        print("resume_save_path:", save_path, flush=True)
    else:
        print("save_path:", save_path, flush=True)

if is_dist_avail_and_initialized():
    dist.barrier()


def _safe_stage_commit(stage_path, target_path, label):
    """把/dev/shm中的完整文件复制到数据盘临时文件，再原子提交。"""
    target_path = os.path.abspath(target_path)
    target_dir = os.path.dirname(target_path)
    stage_size = os.path.getsize(stage_path)
    disk_tmp_path = None

    if stage_size <= 0:
        raise RuntimeError(f"[safe_io] empty stage: {label} {stage_path}")

    print(
        f"[safe_io] COPY_BEGIN rank={rank} label={label} "
        f"target={target_path} size_bytes={stage_size}",
        flush=True,
    )
    try:
        fd, disk_tmp_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(target_path)}.ukt_s2_io_{os.getpid()}_",
            suffix=".tmp",
            dir=target_dir,
        )
        os.close(fd)

        subprocess.run(
            ["/usr/bin/cp", "--reflink=never", "--", stage_path, disk_tmp_path],
            check=True,
        )
        disk_size = os.path.getsize(disk_tmp_path)
        if disk_size != stage_size:
            raise RuntimeError(
                f"[safe_io] copy size mismatch label={label} "
                f"stage={stage_size} disk={disk_size}"
            )
        print(
            f"[safe_io] COPIED rank={rank} label={label} "
            f"size_bytes={disk_size}",
            flush=True,
        )

        os.replace(disk_tmp_path, target_path)
        disk_tmp_path = None
        print(
            f"[safe_io] COMMITTED rank={rank} label={label} "
            f"target={target_path}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[safe_io] FAILED rank={rank} label={label} "
            f"phase=commit error={exc!r}",
            flush=True,
        )
        raise
    finally:
        if disk_tmp_path is not None and os.path.exists(disk_tmp_path):
            os.remove(disk_tmp_path)


def safe_torch_save(obj, target_path, label=None):
    """PyTorch对象: /dev/shm序列化、cp中转、原子替换。"""
    label = str(label or os.path.basename(str(target_path)))
    started_at = time.perf_counter()
    stage_path = None
    print(
        f"[safe_io] BEGIN rank={rank} type=torch label={label} "
        f"target={target_path}",
        flush=True,
    )
    try:
        fd, stage_path = tempfile.mkstemp(
            prefix=f"ukt_s2_io_{os.getpid()}_",
            suffix=".pt",
            dir="/dev/shm",
        )
        os.close(fd)
        torch.save(obj, stage_path)
        print(
            f"[safe_io] STAGED rank={rank} type=torch label={label} "
            f"size_bytes={os.path.getsize(stage_path)}",
            flush=True,
        )
        _safe_stage_commit(stage_path, target_path, label)
        print(
            f"[safe_io] DONE rank={rank} type=torch label={label} "
            f"seconds={time.perf_counter() - started_at:.2f}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[safe_io] FAILED rank={rank} type=torch label={label} "
            f"error={exc!r}",
            flush=True,
        )
        raise
    finally:
        if stage_path is not None and os.path.exists(stage_path):
            os.remove(stage_path)


def safe_append_text(target_path, text, header=None, label=None):
    """小型文本日志: 旧文件cp到/dev/shm、追加、cp回数据盘并原子替换。"""
    if not isinstance(text, str) or (header is not None and not isinstance(header, str)):
        raise TypeError("safe_append_text requires text/header to be str")

    label = str(label or os.path.basename(str(target_path)))
    started_at = time.perf_counter()
    stage_path = None
    target_path = os.path.abspath(target_path)
    print(
        f"[safe_io] BEGIN rank={rank} type=append label={label} "
        f"target={target_path}",
        flush=True,
    )
    try:
        fd, stage_path = tempfile.mkstemp(
            prefix=f"ukt_s2_io_{os.getpid()}_",
            suffix=".txt",
            dir="/dev/shm",
        )
        os.close(fd)

        if os.path.isfile(target_path):
            print(
                f"[safe_io] RESTORE_BEGIN rank={rank} label={label}",
                flush=True,
            )
            subprocess.run(
                ["/usr/bin/cp", "--reflink=never", "--", target_path, stage_path],
                check=True,
            )
            print(
                f"[safe_io] RESTORED rank={rank} label={label} "
                f"size_bytes={os.path.getsize(stage_path)}",
                flush=True,
            )

        old_size = os.path.getsize(stage_path)
        with open(stage_path, "ab") as stream:
            if old_size == 0 and header is not None:
                stream.write(header.encode("utf-8"))
            stream.write(text.encode("utf-8"))

        print(
            f"[safe_io] STAGED rank={rank} type=append label={label} "
            f"size_bytes={os.path.getsize(stage_path)}",
            flush=True,
        )
        _safe_stage_commit(stage_path, target_path, label)
        print(
            f"[safe_io] DONE rank={rank} type=append label={label} "
            f"seconds={time.perf_counter() - started_at:.2f}",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[safe_io] FAILED rank={rank} type=append label={label} "
            f"error={exc!r}",
            flush=True,
        )
        raise
    finally:
        if stage_path is not None and os.path.exists(stage_path):
            os.remove(stage_path)


def reduce_epoch_loss(loss_sum_local, count_local):
    stats = torch.tensor(
        [float(loss_sum_local), float(count_local)],
        dtype=torch.float64,
        device=device,
    )

    if is_dist_avail_and_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    total_sum = float(stats[0].item())
    total_count = float(stats[1].item())
    if total_count <= 0.0:
        return 0.0
    return total_sum / total_count


def append_epoch_logs(
    save_path,
    epoch,
    avg_train_loss,
    avg_valid_loss,
    avg_train_direct_loss,
    avg_valid_direct_loss,
    avg_train_diffusion_loss,
    avg_valid_diffusion_loss,
    epoch_joint_alpha,
    avg_valid_v_mae,
    avg_valid_flow_mae,
    epoch_learning_rate,
    epoch_time,
):
    # 原有文件名、字段、格式及逐Epoch追加语义全部保留。
    safe_append_text(
        os.path.join(save_path, "avg_train_losses.txt"),
        f"{epoch}\t{avg_train_loss}\n",
    )
    safe_append_text(
        os.path.join(save_path, "avg_valid_losses.txt"),
        f"{epoch}\t{avg_valid_loss}\n",
    )

    safe_append_text(
        os.path.join(save_path, "epoch_loss_components.tsv"),
        (
            f"{epoch}\t{epoch_joint_alpha:.8f}\t"
            f"{avg_train_direct_loss:.10e}\t{avg_valid_direct_loss:.10e}\t"
            f"{avg_train_diffusion_loss:.10e}\t{avg_valid_diffusion_loss:.10e}\t"
            f"{avg_train_loss:.10e}\t{avg_valid_loss:.10e}\n"
        ),
        header=(
            "epoch\tjoint_alpha\ttrain_direct_loss\tvalid_direct_loss\t"
            "train_diffusion_loss\tvalid_diffusion_loss\t"
            "train_joint_loss\tvalid_joint_loss\n"
        ),
    )
    safe_append_text(
        os.path.join(save_path, "avg_valid_v_mae.txt"),
        f"{epoch}\t{avg_valid_v_mae}\n",
    )
    safe_append_text(
        os.path.join(save_path, "avg_valid_flow_mae.txt"),
        f"{epoch}\t{avg_valid_flow_mae}\n",
    )
    safe_append_text(
        os.path.join(save_path, "learning_rates.txt"),
        f"{epoch}\t{epoch_learning_rate}\n",
    )
    safe_append_text(
        os.path.join(save_path, "epoch_times.txt"),
        f"{epoch}\t{epoch_time}\n",
    )

def move_optimizer_state_to_device(optimizer, target_device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(target_device)


class ModelEMA:
    """
    仅在rank0维护可训练参数的指数滑动平均。

    raw model始终负责forward/backward/optimizer step；
    EMA不参与梯度计算，也不改变训练objective。
    每次真正成功的optimizer step后更新一次。
    """

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {}
        self.copy_from_model(model)

    @torch.no_grad()
    def copy_from_model(self, model):
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, model):
        one_minus_decay = 1.0 - self.decay

        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue

            if name not in self.shadow:
                raise KeyError(
                    "EMA shadow missing trainable parameter: "
                    f"{name}"
                )

            self.shadow[name].mul_(
                self.decay
            ).add_(
                parameter.detach(),
                alpha=one_minus_decay,
            )

        self.num_updates += 1

    @torch.no_grad()
    def load_model_state_dict(
        self,
        ema_model_state_dict,
        num_updates=0,
    ):
        missing = []

        for name, shadow_tensor in self.shadow.items():
            source = ema_model_state_dict.get(
                name,
                None,
            )

            if source is None:
                missing.append(name)
                continue

            shadow_tensor.copy_(
                source.to(
                    device=shadow_tensor.device,
                    dtype=shadow_tensor.dtype,
                )
            )

        if len(missing) > 0:
            raise KeyError(
                "EMA checkpoint is missing trainable parameters: "
                f"{missing[:20]}"
            )

        self.num_updates = int(num_updates)

    @torch.no_grad()
    def build_model_state_dict(self, model):
        raw_state = model.state_dict()
        ema_state = {}

        for name, tensor in raw_state.items():
            source = (
                self.shadow[name]
                if name in self.shadow
                else tensor.detach()
            )

            ema_state[name] = (
                source.detach()
                .cpu()
                .clone()
            )

        return ema_state


def build_model_state_dict_cpu(model):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def get_rng_state_for_checkpoint():
    rng_state = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "cudnn_benchmark": bool(
            torch.backends.cudnn.benchmark
        ),
        "cudnn_deterministic": bool(
            torch.backends.cudnn.deterministic
        ),
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
    }

    if torch.cuda.is_available() and device.type == "cuda":
        rng_state["torch_cuda_current"] = torch.cuda.get_rng_state(device).cpu()
    else:
        rng_state["torch_cuda_current"] = None

    return rng_state


def gather_rng_states_for_checkpoint():
    local_rng_state = get_rng_state_for_checkpoint()

    if is_dist_avail_and_initialized():
        rng_state_all = [None for _ in range(world_size)]
        dist.all_gather_object(rng_state_all, local_rng_state)
        return rng_state_all

    return [local_rng_state]


def restore_rng_state_from_checkpoint(ckpt):
    rng_state = None

    if "rng_state_all" in ckpt and isinstance(ckpt["rng_state_all"], list):
        rng_state_all = ckpt["rng_state_all"]
        if 0 <= int(rank) < len(rng_state_all):
            rng_state = rng_state_all[int(rank)]

    if rng_state is None and "rng_state" in ckpt:
        rng_state = ckpt["rng_state"]

    if rng_state is None:
        if is_main_process():
            print(
                "[resume] checkpoint has no rng_state/rng_state_all; "
                "RNG restore skipped.",
                flush=True,
            )
        return

    if "python_random" in rng_state:
        random.setstate(rng_state["python_random"])

    if "numpy_random" in rng_state:
        np.random.set_state(rng_state["numpy_random"])

    if "torch_cpu" in rng_state and rng_state["torch_cpu"] is not None:
        torch.set_rng_state(rng_state["torch_cpu"].cpu())

    if (
        torch.cuda.is_available()
        and device.type == "cuda"
        and rng_state.get("torch_cuda_current", None) is not None
    ):
        torch.cuda.set_rng_state(
            rng_state["torch_cuda_current"].cpu(),
            device=device,
        )

    if "cudnn_benchmark" in rng_state:
        torch.backends.cudnn.benchmark = bool(
            rng_state["cudnn_benchmark"]
        )

    if "cudnn_deterministic" in rng_state:
        torch.backends.cudnn.deterministic = bool(
            rng_state["cudnn_deterministic"]
        )

    if "deterministic_algorithms" in rng_state:
        torch.use_deterministic_algorithms(
            bool(
                rng_state[
                    "deterministic_algorithms"
                ]
            ),
            warn_only=False,
        )

def build_current_resume_check_config():
    return {
        "input_len": input_len,
        "output_len": output_len,
        "condition_channels": 157,
        "residual_channels": 39,
        "diffusion_steps": diffusion_steps,
        "base_channels": base_channels,
        "time_dim": time_dim,
        "prediction_type": prediction_type,
        "beta_schedule": beta_schedule,
        "beta_start": beta_start,
        "beta_end": beta_end,
        "rescale_betas_zero_snr": (
            rescale_betas_zero_snr
        ),
        "groups": groups,
        "dropout": dropout,
        "use_mid_attention": use_mid_attention,
        "use_temporal_mid_attention": (
            use_temporal_mid_attention
        ),
        "history_len": input_len,
        "history_encoder_channels": base_channels,
        "out_init_std": out_init_std,

        "corrector_arch": (
            "RFV27ConditionalSpatiotemporalResNetCorrector"
        ),

        "corrector_condition_channels": (
            corrector_condition_channels
        ),

        "corrector_spatial_channels": list(
            corrector_spatial_channels
        ),

        "corrector_tcn_layers": (
            corrector_tcn_layers
        ),

        "corrector_use_ukt_condition": (
            corrector_use_ukt_condition
        ),

        "lambda_corrector_v": (
            lambda_corrector_v
        ),

        "lambda_corrector_flow": (
            lambda_corrector_flow
        ),

        "enable_corrector": bool(
            enable_corrector
        ),

        "corrector_training_mode": (
            "joint_stop_gradient_x0_plus_total_flow"
            if enable_corrector
            else "disabled_unet_only"
        ),

        "sample_source_mode": (
            "full_sequence_npy_memmap_"
            "online_frozen_old_ukt"
        ),
        "online_ybase": True,
        "old_ukt_state_dict_path": (
            ukt_state_dict_path
        ),
        "old_ukt_use_amp": (
            old_ukt_use_amp
        ),
        "old_ukt_strict_load": (
            old_ukt_strict_load
        ),
        "old_ukt_lr": old_ukt_lr,
        "old_ukt_clip_value": old_ukt_clip_value,
        "training_design": RESUME_TRAINING_DESIGN_ID,
        "joint_alpha": joint_alpha,
        "joint_grad_mode": joint_grad_mode,
        "weak_feedback_max_ratio": weak_feedback_max_ratio,
        "lambda_ddim_center": lambda_ddim_center,
        "ddim_center_negative_weight": ddim_center_negative_weight,
        "ddim_center_positive_tolerance_sv": ddim_center_positive_tolerance_sv,
        "lambda_ddim_amplitude": lambda_ddim_amplitude,
        "ddim_amplitude_quantile": ddim_amplitude_quantile,
        "ddim_center_every": ddim_center_every,
        "ddim_center_members": ddim_center_members,
        "ddim_center_steps": ddim_center_steps,
        "ddim_center_grad_steps": ddim_center_grad_steps,
        "old_ukt_training": True,
        "old_ukt_trainable_scope": "rnn2_only",
        "old_ukt_supervision": "UKT_Flow12_SmoothL1_plus_V12",
        "lambda_old_v12": lambda_old_v12,
        "lambda_old_flow12": lambda_old_flow12,
        "old_ukt_flow_lead_weights": list(old_ukt_flow_lead_weights),
        "lambda_energy": lambda_energy,
        "energy_quantile": energy_quantile,
        "energy_max_t": energy_max_t,

        "train_sampler_mode": (
            train_sampler_mode
        ),
        "train_block_size": (
            train_block_size
            if train_sampler_mode
            == "block_shuffle_distributed"
            else None
        ),
        "train_sampler_seed": (
            train_sampler_seed
        ),
        "experiment_seed": (
            experiment_seed
        ),
        "cudnn_benchmark": (
            cudnn_benchmark
        ),
        "cudnn_deterministic": (
            cudnn_deterministic
        ),
        "deterministic_algorithms": (
            deterministic_algorithms
        ),

        "fixed_valid_diffusion": (
            fixed_valid_diffusion
        ),
        "valid_t_seed": valid_t_seed,
        "valid_noise_seed": valid_noise_seed,
        "valid_sampler_mode": (
            "no_padding_distributed_eval"
            if distributed
            else "sequential"
        ),

        "x_hist_source_mode": "npy_memmap",
        "x_hist_frames_start_idx": (
            x_hist_frames_start_idx
        ),
        "online_residual_target": True,

        "history_len": input_len,
        "history_context_channels": base_channels,

        "condition_mode": (
            "y_base_plus_full_x_hist_conditional_3d_unet"
        ),

        "condition_fusion_mode": (
            "residual_projection_plus_condition_projection_plus_lead_embedding"
        ),

        "condition_scales": (
            "x_hist_TC_flatten_1x1_conv2d_then_broadcast"
        ),

        "lead_condition_mode": (
            "learnable_lead_embedding_and_full_history_context"
        ),

        "history_anchor_mode": (
            "all_12_real_history_frames"
        ),

        "decoder_condition_skip": (
            "standard_unet_residual_skip"
        ),

        "condition_history_len": input_len,
        "condition_future_len": output_len,

        "loss_design": (
            "v_prediction_p2_denoise_"
            "plus_optional_DDIM_UKT_unbiased_center_and_hinge_amplitude_"
            "Kstep_gradient_cache_no_direct_feedback"
        ),

        "lambda_v_denoise": (
            lambda_v_denoise
        ),

        "lambda_v_structure": (
            lambda_v_structure
        ),

        "structure_scale_weights": list(
            structure_scale_weights
        ),

        "structure_pool_sizes": [
            1,
            2,
            4,
        ],

        "structure_ukt_region_boost": (
            structure_ukt_region_boost
        ),

        "structure_ukt_region_definition": (
            "existing_ukt_transport_support_"
            "Vdepth0_28_H37_38_W21_25"
        ),

        "structure_timestep_weighting": (
            "reuse_flow_piecewise_full_low_mid__"
            "linear_transition_to_configured_floor__"
            "configured_floor_high_noise"
        ),

        "lambda_flow": (
            lambda_flow
        ),

        "flow_high_noise_start_t": (
            flow_high_noise_start_t
        ),

        "flow_high_noise_end_t": (
            flow_high_noise_end_t
        ),

        "flow_high_noise_min_weight": (
            flow_high_noise_min_weight
        ),

        "flow_timestep_weighting": (
            "piecewise_full_low_mid__"
            "linear_transition_to_configured_floor__"
            "configured_floor_high_noise"
        ),

        "flow_epoch_anneal_start_epoch": (
            flow_epoch_anneal_start_epoch
        ),

        "flow_epoch_anneal_end_epoch": (
            flow_epoch_anneal_end_epoch
        ),

        "flow_epoch_min_weight": (
            flow_epoch_min_weight
        ),

        "flow_epoch_weighting": (
            "full_early__linear_transition__configured_min_late"
        ),

        "flow_label_cache_path": flow_label_cache_path,
        "flow_label_assembly_sha256": (
            _v31_inline_assembly_hash()
        ),
        "flow_label_allow_leakage": bool(
            FLOW_LABEL_ASSEMBLY_CONFIG[
                "allow_oracle_leakage"
            ]
        ),

        "flow_lead_weights": list(
            flow_lead_weights
        ),

        "flow_lead_weighting": (
            "fixed_positive_mean1_transport_aux_only"
        ),

        "flow_transport_definition": (
            "total_ukt_only"
        ),

        "flow_scale_source": (
            "cache_train_per_lead_total_flow_std"
        ),
        "p2_gamma": (
            p2_gamma
        ),
        "p2_k": (
            p2_k
        ),


        "lr_scheduler": lr_scheduler,
        "lr_milestones": list(
            lr_milestones
        ),
        "lr_gamma": lr_gamma,

        "ema_decay": ema_decay,

        "candidate_save_epochs": list(
            candidate_save_epochs
        ),

        "evaluation_weights": (
            "raw_and_ema_offline_validation_compare"
        ),

        "sampling_selection_policy": (
            "selftest_sanity_check_only__"
            "multi_period_causal_validation__"
            "center_skill_first__raw_vs_ema__"
            "sampler_tuning_on_validation_only"
        ),

        "sampling_early_stop": False,

        "final_checkpoint_selection": (
            "offline_multi_period_causal_validation_"
            "center_skill_first_then_probabilistic_metrics_"
            "then_sampler_tuning"
        ),

        "test_used_for_selection": False,

        "use_ocean_mask_loss": (
            use_ocean_mask_loss
        ),
        "mask_noise": mask_noise,
        "mask_condition": mask_condition,
        "mask_generated_residual": (
            mask_generated_residual
        ),
    }
def check_resume_config_compatibility(ckpt):
    if not resume_check_config:
        raise RuntimeError(
            "RFV_Vonly_31 requires "
            "--resume_check_config true. "
            "Flow label assembly compatibility "
            "must not be bypassed."
        )

    ckpt_config = ckpt.get(
        "model_config",
        {},
    )
    for key in (
        "old_ukt_trainable_scope", "old_ukt_supervision", "training_design",
    ):
        if key not in ckpt_config:
            raise RuntimeError(
                f"V34 resume rejected: missing {key!r} in checkpoint. "
                "Start V34 with --resume false; do not resume V33 optimizer state."
            )

    current_config = (
        build_current_resume_check_config()
    )

    checkpoint_assembly_hash = ckpt_config.get(
        "flow_label_assembly_sha256",
        None,
    )

    current_assembly_hash = current_config[
        "flow_label_assembly_sha256"
    ]

    if checkpoint_assembly_hash != current_assembly_hash:
        raise RuntimeError(
            "Flow label assembly configuration mismatch. "
            f"checkpoint={checkpoint_assembly_hash}, "
            f"current={current_assembly_hash}. "
            "Do not resume training with different "
            "input/Flow label mappings."
        )

    mismatches = []

    old_condition_mode = ckpt_config.get(
        "condition_mode",
        "y_base_only",
    )
    current_condition_mode = current_config[
        "condition_mode"
    ]

    if (
        old_condition_mode
        != current_condition_mode
    ):
        mismatches.append(
            (
                "condition_mode",
                old_condition_mode,
                current_condition_mode,
            )
        )
    for key, cur_value in current_config.items():
        # Candidate保存计划只影响文件保存频率，
        # 不改变模型、优化器或训练过程，允许Resume时修改。
        if key == "candidate_save_epochs":
            continue

        if key not in ckpt_config:
            continue

        old_value = ckpt_config[key]    
        if isinstance(cur_value, float):
            same = abs(float(old_value) - float(cur_value)) <= 1e-12
        else:
            same = old_value == cur_value

        if not same:
            mismatches.append((key, old_value, cur_value))

    if len(mismatches) > 0:
        text = "\n".join(
            [f"  {key}: checkpoint={old} current={cur}" for key, old, cur in mismatches[:30]]
        )
        raise RuntimeError(
            "Resume config mismatch detected. "
            "如果你明确要用旧模型继续 fine-tune 新 loss，请设置 --resume_check_config false。\n"
            + text
        )


def torch_load_full_checkpoint(path, map_location="cpu"):
    """
    加载完整训练 checkpoint。

    这里不能只按 weights_only 加载，因为 RFV3 resume checkpoint 里包含:
        args_dict
        rng_state_all
        numpy_random
        python_random
        optimizer_state_dict
        scaler_state_dict

    新版 PyTorch 可能默认 weights_only=True，因此这里显式关闭。
    为兼容旧版 PyTorch，如果 weights_only 参数不存在，则自动回退。
    """
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=map_location,
        )


def save_analysis_candidate_checkpoint(
    latest_obj,
    filename,
    best_type,
    metric_name,
    metric_value,
    checkpoint_role="analysis_candidate",
):
    """
    候选模型统一保存入口。

    candidate checkpoint只服务于训练结束后的离线validation选择，
    因此保留raw/EMA模型权重、模型配置和诊断信息，
    不重复保存optimizer/scaler/scheduler/RNG等训练恢复状态。

    完整resume始终使用latest.pt。
    """
    if not is_main_process():
        return

    candidate_obj = dict(
        latest_obj
    )

    # ---------------------------------------------------------
    # candidate只用于离线模型选择，
    # 不需要重复保存完整训练恢复状态。
    # ---------------------------------------------------------
    for key in [
        "optimizer_state_dict",
        "old_ukt_optimizer_state_dict",
        "old_ukt_scheduler_state_dict",
        "scaler_state_dict",
        "scheduler_state_dict",
        "rng_state_all",
    ]:
        candidate_obj.pop(
            key,
            None,
        )

    candidate_training_resume = dict(
        candidate_obj.get(
            "training_resume",
            {},
        )
    )

    candidate_training_resume.update(
        {
            "resume_supported": False,
            "optimizer_saved": False,
            "ema_saved": True,
            "scaler_saved": False,
            "scheduler_saved": False,
            "rng_saved_per_rank": False,
            "candidate_is_lightweight": True,
        }
    )

    candidate_obj[
        "training_resume"
    ] = candidate_training_resume

    candidate_obj[
        "checkpoint_format"
    ] = (
        "conditional_diffusion_selection_"
        "candidate_v1_raw_ema"
    )

    candidate_obj[
        "checkpoint_role"
    ] = str(
        checkpoint_role
    )

    candidate_obj[
        "is_best_inference"
    ] = False

    candidate_obj[
        "best_type"
    ] = str(
        best_type
    )

    candidate_obj[
        "candidate_metric_name"
    ] = str(
        metric_name
    )

    candidate_obj[
        "candidate_metric_value"
    ] = float(
        metric_value
    )

    safe_torch_save(
        candidate_obj,
        os.path.join(save_path, str(filename)),
        label=f"candidate:{filename}",
    )


    print(
        "[checkpoint] saved "
        f"{filename} "
        f"{metric_name}="
        f"{float(metric_value):.6e} "
        f"role={checkpoint_role} "
        "format=lightweight_raw_ema_selection_candidate",
        flush=True,
    )


# =============================================================================
# 5.1 Time profiling utilities
# =============================================================================

WALL_TIME_PROFILE_KEYS = [
    "data_wait",
    "profile_prepare",
    "h2d",
    "old_ukt_online",
    "online_residual_prepare",
    "zero_grad",
    "ddp_pre_forward_wait",
    "forward_loss",
    "backward",
    "grad_clip",
    "optimizer_step",
    "metric_item",
    "audit",
    "log",
    "total",
]

TIME_PROFILE_KEYS = (
    WALL_TIME_PROFILE_KEYS
    + DATASET_PROFILE_KEYS
)


def profile_now():
    if (
        enable_time_profile
        and time_profile_sync_cuda
        and device.type == "cuda"
    ):
        torch.cuda.synchronize(device)

    return time.perf_counter()


def new_time_profile_accum():
    return {
        "all_sum": {
            key: 0.0
            for key in TIME_PROFILE_KEYS
        },
        "steady_sum": {
            key: 0.0
            for key in TIME_PROFILE_KEYS
        },
        "all_batch_count": 0.0,
        "all_sample_count": 0.0,
        "steady_batch_count": 0.0,
        "steady_sample_count": 0.0,
        "warmup_batch_count": 0.0,
        "warmup_sample_count": 0.0,
    }


def add_time_profile_sample(
    acc,
    timings,
    sample_count,
    batch_idx,
):
    sample_count = max(
        int(sample_count),
        1,
    )
    batch_idx = int(batch_idx)

    for key in TIME_PROFILE_KEYS:
        value = float(
            timings.get(key, 0.0)
        )

        acc["all_sum"][key] += value

    acc["all_batch_count"] += 1.0
    acc["all_sample_count"] += float(
        sample_count
    )

    is_warmup = (
        batch_idx
        < int(time_profile_warmup_batches)
    )

    if is_warmup:
        acc["warmup_batch_count"] += 1.0
        acc["warmup_sample_count"] += float(
            sample_count
        )
    else:
        for key in TIME_PROFILE_KEYS:
            value = float(
                timings.get(key, 0.0)
            )

            acc["steady_sum"][key] += value

        acc["steady_batch_count"] += 1.0
        acc["steady_sample_count"] += float(
            sample_count
        )


def get_running_time_profile(
    acc,
    steady=False,
):
    prefix = (
        "steady"
        if steady
        else "all"
    )

    sample_count = float(
        acc.get(
            f"{prefix}_sample_count",
            0.0,
        )
    )

    sample_count_safe = max(
        sample_count,
        1.0,
    )

    sum_dict = acc.get(
        f"{prefix}_sum",
        {},
    )

    out = {
        key: float(
            sum_dict.get(key, 0.0)
        ) / sample_count_safe
        for key in TIME_PROFILE_KEYS
    }

    out["batch_count"] = float(
        acc.get(
            f"{prefix}_batch_count",
            0.0,
        )
    )
    out["sample_count"] = sample_count
    out["warmup_batch_count"] = float(
        acc.get(
            "warmup_batch_count",
            0.0,
        )
    )
    out["warmup_sample_count"] = float(
        acc.get(
            "warmup_sample_count",
            0.0,
        )
    )

    return out

def should_print_time_profile():
    if not enable_time_profile:
        return False

    if time_profile_rank0_only:
        return is_main_process()

    return True


def _sample_id_list(sample_id):
    if torch.is_tensor(sample_id):
        return [
            int(v)
            for v in (
                sample_id.detach()
                .cpu()
                .view(-1)
                .tolist()
            )
        ]

    if isinstance(
        sample_id,
        (list, tuple),
    ):
        return [
            int(v)
            for v in sample_id
        ]

    return [int(sample_id)]


def _format_dataset_each(
    sample_id,
    dataset_profile,
):
    if (
        dataset_profile is None
        or not time_profile_print_dataset_each
    ):
        return "dataset_each=disabled"

    profile_cpu = (
        dataset_profile
        .detach()
        .cpu()
        .double()
    )

    if profile_cpu.ndim == 1:
        profile_cpu = profile_cpu.unsqueeze(0)

    sample_ids = _sample_id_list(
        sample_id
    )

    item_text_list = []

    row_num = min(
        len(sample_ids),
        int(profile_cpu.size(0)),
    )

    for row_idx in range(row_num):
        values = profile_cpu[
            row_idx
        ].tolist()

        item_text_list.append(
            f"sid={sample_ids[row_idx]}:"
            f"index={float(values[0]):.4f}s,"
            f"mmap={float(values[1]):.4f}s,"
            f"prepare={float(values[2]):.4f}s,"
            f"total={float(values[3]):.4f}s"
        )

    return (
        "dataset_each["
        + ";".join(item_text_list)
        + "]"
    )


def _format_profile_body(
    prefix,
    values,
    keys,
):
    return " ".join(
        [
            f"{prefix}{key}="
            f"{float(values.get(key, 0.0)):.4f}s"
            for key in keys
        ]
    )


def _format_wall_share(
    prefix,
    values,
):
    total = max(
        float(values.get("total", 0.0)),
        1e-12,
    )

    return " ".join(
        [
            f"{prefix}{key}="
            f"{100.0 * float(values.get(key, 0.0)) / total:.1f}%"
            for key in WALL_TIME_PROFILE_KEYS
            if key != "total"
        ]
    )


def format_time_profile(
    split_name,
    epoch,
    batch_idx,
    sample_id,
    timings,
    accum,
    sample_count,
    dataset_profile,
):
    sample_count = max(
        int(sample_count),
        1,
    )

    running_all = get_running_time_profile(
        accum,
        steady=False,
    )

    running_steady = get_running_time_profile(
        accum,
        steady=True,
    )

    current_per_sample = {
        key: float(
            timings.get(key, 0.0)
        ) / float(sample_count)
        for key in TIME_PROFILE_KEYS
    }

    current_wall_body = _format_profile_body(
        "",
        timings,
        WALL_TIME_PROFILE_KEYS,
    )

    current_wall_per_sample_body = (
        _format_profile_body(
            "",
            current_per_sample,
            WALL_TIME_PROFILE_KEYS,
        )
    )

    current_dataset_per_sample_body = (
        _format_profile_body(
            "",
            current_per_sample,
            DATASET_PROFILE_KEYS,
        )
    )

    all_wall_body = _format_profile_body(
        "avg_",
        running_all,
        WALL_TIME_PROFILE_KEYS,
    )

    all_dataset_body = _format_profile_body(
        "avg_",
        running_all,
        DATASET_PROFILE_KEYS,
    )

    steady_wall_body = _format_profile_body(
        "avg_",
        running_steady,
        WALL_TIME_PROFILE_KEYS,
    )

    steady_dataset_body = _format_profile_body(
        "avg_",
        running_steady,
        DATASET_PROFILE_KEYS,
    )

    all_share_body = _format_wall_share(
        "pct_",
        running_all,
    )

    steady_share_body = _format_wall_share(
        "pct_",
        running_steady,
    )

    is_warmup = (
        int(batch_idx)
        < int(time_profile_warmup_batches)
    )

    dataset_each_body = _format_dataset_each(
        sample_id=sample_id,
        dataset_profile=dataset_profile,
    )

    return (
        f"[time_profile_{split_name}_sample] "
        f"epoch={epoch} "
        f"rank={rank} "
        f"batch={batch_idx} "
        f"sample_id={sample_id_to_string(sample_id)} "
        f"local_batch_size={sample_count} "
        f"warmup={is_warmup} "
        f"seen_batches_all="
        f"{int(running_all['batch_count'])} "
        f"seen_samples_all="
        f"{int(running_all['sample_count'])} "
        f"seen_batches_steady="
        f"{int(running_steady['batch_count'])} "
        f"seen_samples_steady="
        f"{int(running_steady['sample_count'])} "
        f"current_batch_wall[{current_wall_body}] "
        f"current_per_sample_wall["
        f"{current_wall_per_sample_body}] "
        f"current_per_sample_dataset["
        f"{current_dataset_per_sample_body}] "
        f"{dataset_each_body} "
        f"running_avg_all_per_sample_wall["
        f"{all_wall_body}] "
        f"running_avg_all_per_sample_dataset["
        f"{all_dataset_body}] "
        f"running_share_all_wall["
        f"{all_share_body}] "
        f"running_avg_steady_per_sample_wall["
        f"{steady_wall_body}] "
        f"running_avg_steady_per_sample_dataset["
        f"{steady_dataset_body}] "
        f"running_share_steady_wall["
        f"{steady_share_body}]"
    )


def reduce_time_profile_accum(acc):
    all_values = [
        float(
            acc["all_sum"].get(key, 0.0)
        )
        for key in TIME_PROFILE_KEYS
    ]

    steady_values = [
        float(
            acc["steady_sum"].get(key, 0.0)
        )
        for key in TIME_PROFILE_KEYS
    ]

    count_values = [
        float(
            acc.get("all_batch_count", 0.0)
        ),
        float(
            acc.get("all_sample_count", 0.0)
        ),
        float(
            acc.get("steady_batch_count", 0.0)
        ),
        float(
            acc.get("steady_sample_count", 0.0)
        ),
        float(
            acc.get("warmup_batch_count", 0.0)
        ),
        float(
            acc.get("warmup_sample_count", 0.0)
        ),
    ]

    tensor = torch.tensor(
        (
            all_values
            + steady_values
            + count_values
        ),
        dtype=torch.float64,
        device=device,
    )

    if is_dist_avail_and_initialized():
        dist.all_reduce(
            tensor,
            op=dist.ReduceOp.SUM,
        )

    key_num = len(TIME_PROFILE_KEYS)

    all_sum_tensor = tensor[
        :key_num
    ]

    steady_sum_tensor = tensor[
        key_num:2 * key_num
    ]

    count_tensor = tensor[
        2 * key_num:
    ]

    all_batch_count = float(
        count_tensor[0].item()
    )
    all_sample_count = float(
        count_tensor[1].item()
    )
    steady_batch_count = float(
        count_tensor[2].item()
    )
    steady_sample_count = float(
        count_tensor[3].item()
    )
    warmup_batch_count = float(
        count_tensor[4].item()
    )
    warmup_sample_count = float(
        count_tensor[5].item()
    )

    all_sample_safe = max(
        all_sample_count,
        1.0,
    )
    steady_sample_safe = max(
        steady_sample_count,
        1.0,
    )

    all_avg = {
        key: float(
            all_sum_tensor[idx].item()
        ) / all_sample_safe
        for idx, key in enumerate(
            TIME_PROFILE_KEYS
        )
    }

    steady_avg = {
        key: float(
            steady_sum_tensor[idx].item()
        ) / steady_sample_safe
        for idx, key in enumerate(
            TIME_PROFILE_KEYS
        )
    }

    return {
        "all_avg": all_avg,
        "steady_avg": steady_avg,
        "all_batch_count": all_batch_count,
        "all_sample_count": all_sample_count,
        "steady_batch_count": steady_batch_count,
        "steady_sample_count": steady_sample_count,
        "warmup_batch_count": warmup_batch_count,
        "warmup_sample_count": warmup_sample_count,
    }


def print_epoch_time_profile(
    split_name,
    epoch,
    acc,
):
    reduced = reduce_time_profile_accum(
        acc
    )

    if not is_main_process():
        return

    all_avg = reduced["all_avg"]
    steady_avg = reduced["steady_avg"]

    all_wall_body = _format_profile_body(
        "avg_",
        all_avg,
        WALL_TIME_PROFILE_KEYS,
    )

    all_dataset_body = _format_profile_body(
        "avg_",
        all_avg,
        DATASET_PROFILE_KEYS,
    )

    steady_wall_body = _format_profile_body(
        "avg_",
        steady_avg,
        WALL_TIME_PROFILE_KEYS,
    )

    steady_dataset_body = _format_profile_body(
        "avg_",
        steady_avg,
        DATASET_PROFILE_KEYS,
    )

    all_share_body = _format_wall_share(
        "pct_",
        all_avg,
    )

    steady_share_body = _format_wall_share(
        "pct_",
        steady_avg,
    )

    print(
        f"[time_profile_{split_name}_epoch] "
        f"epoch={epoch} "
        f"all_batches="
        f"{int(reduced['all_batch_count'])} "
        f"all_samples="
        f"{int(reduced['all_sample_count'])} "
        f"steady_batches="
        f"{int(reduced['steady_batch_count'])} "
        f"steady_samples="
        f"{int(reduced['steady_sample_count'])} "
        f"warmup_batches="
        f"{int(reduced['warmup_batch_count'])} "
        f"warmup_samples="
        f"{int(reduced['warmup_sample_count'])} "
        f"all_avg_per_sample_wall["
        f"{all_wall_body}] "
        f"all_avg_per_sample_dataset["
        f"{all_dataset_body}] "
        f"all_share_wall["
        f"{all_share_body}] "
        f"steady_avg_per_sample_wall["
        f"{steady_wall_body}] "
        f"steady_avg_per_sample_dataset["
        f"{steady_dataset_body}] "
        f"steady_share_wall["
        f"{steady_share_body}]",
        flush=True,
    )


def sample_training_timesteps(
    batch_size_now,
    timesteps,
    target_device,
):
    """
    standard-q训练固定使用Uniform(0, T-1) timestep采样。

    P2只改变不同timestep样本对主v-denoise loss的权重，
    不改变timestep本身的采样分布。
    """
    if train_t_sampling_mode != "uniform":
        raise RuntimeError(
            "RFV_Vonly_21 requires "
            "train_t_sampling_mode=uniform, "
            f"got {train_t_sampling_mode}"
        )

    return torch.randint(
        0,
        int(timesteps),
        (int(batch_size_now),),
        device=target_device,
        dtype=torch.long,
    )

def build_p2_weight_by_t(
    model_ref,
    t,
    ref_tensor,
    gamma,
    k,
):
    """
    P2-style weighting:
        weight(t) = 1 / (k + SNR(t)) ** gamma

    这里只对主V-denoise MSE加权；
    delta-flow auxiliary不使用P2。
    """
    if t.ndim != 1:
        raise ValueError(
            f"t should be [B], got {tuple(t.shape)}"
        )

    if int(t.size(0)) != int(ref_tensor.size(0)):
        raise ValueError(
            "t/ref_tensor batch mismatch: "
            f"t={tuple(t.shape)}, "
            f"ref={tuple(ref_tensor.shape)}"
        )

    alpha_bar = model_ref.alphas_cumprod.gather(
        0,
        t.long(),
    ).to(
        device=ref_tensor.device,
        dtype=ref_tensor.dtype,
    )

    snr = (
        alpha_bar
        / (1.0 - alpha_bar).clamp_min(1e-12)
    )

    weight = (
        float(k) + snr
    ).pow(
        -float(gamma)
    )

    if not torch.isfinite(weight).all():
        raise RuntimeError(
            "P2 weight contains NaN or Inf."
        )

    return weight

def build_flow_reliability_weight_by_t(
    model_ref,
    t,
    ref_tensor,
    high_noise_start_t,
    high_noise_end_t,
    high_noise_min_weight,
):
    """
    V21 Flow辅助的timestep reliability weighting。

    t <= high_noise_start_t:
        weight = 1.0

    high_noise_start_t < t < high_noise_end_t:
        从1.0线性衰减到high_noise_min_weight

    t >= high_noise_end_t:
        weight = high_noise_min_weight

    目的：
        保留low/mid-noise下有效的UKT transport alignment，
        同时在接近pure-noise的状态仍保留弱非零UKT anchor，
        避免V20在最困难high-noise端完全失去task-space监督。

    不使用SNR衰减，也不对模型输出做任何clip/clamp。
    """
    if t.ndim != 1:
        raise ValueError(
            f"t should be [B], got {tuple(t.shape)}"
        )

    if int(t.size(0)) != int(
        ref_tensor.size(0)
    ):
        raise ValueError(
            "t/ref_tensor batch mismatch: "
            f"t={tuple(t.shape)}, "
            f"ref={tuple(ref_tensor.shape)}"
        )

    max_t = int(
        model_ref.timesteps
    ) - 1

    start_t = int(
        high_noise_start_t
    )

    end_t = int(
        high_noise_end_t
    )

    min_weight = float(
        high_noise_min_weight
    )

    if not (
        0
        <= start_t
        < end_t
        <= max_t
    ):
        raise ValueError(
            "Flow timestep weighting requires "
            "0 <= start_t < end_t <= T-1, "
            f"got start/end/max="
            f"{start_t}/{end_t}/{max_t}"
        )

    if (
        not np.isfinite(min_weight)
        or not 0.0 <= min_weight <= 1.0
    ):
        raise ValueError(
            "high_noise_min_weight must be finite and in [0,1], "
            f"got {min_weight}"
        )

    t_float = t.to(
        device=ref_tensor.device,
        dtype=ref_tensor.dtype,
    )

    transition_fraction = (
        (
            t_float - float(start_t)
        )
        / float(
            end_t - start_t
        )
    )

    transition_weight = (
        1.0
        - transition_fraction
        * (1.0 - min_weight)
    )

    weight = torch.where(
        t_float <= float(start_t),
        torch.ones_like(t_float),
        transition_weight,
    )

    weight = torch.where(
        t_float >= float(end_t),
        torch.full_like(
            weight,
            min_weight,
        ),
        weight,
    )

    if not torch.isfinite(
        weight
    ).all():
        raise RuntimeError(
            "Flow reliability weight contains NaN/Inf."
        )

    return weight


def build_flow_epoch_weight(
    current_epoch,
    start_epoch,
    end_epoch,
    min_weight,
    ref_tensor,
):
    """
    V16 Flow辅助的epoch-wise annealing。

    current_epoch is None:
        返回1.0。
        用于validation，使跨epoch验证loss保持同一尺度。

    epoch <= start_epoch:
        weight = 1.0

    start_epoch < epoch < end_epoch:
        从1.0线性衰减到min_weight

    epoch >= end_epoch:
        weight = min_weight
    """
    if current_epoch is None:
        value = 1.0

    else:
        epoch_value = int(
            current_epoch
        )

        start_value = int(
            start_epoch
        )

        end_value = int(
            end_epoch
        )

        min_value = float(
            min_weight
        )

        if not (
            1
            <= start_value
            < end_value
        ):
            raise ValueError(
                "Flow epoch annealing requires "
                "1 <= start_epoch < end_epoch, "
                f"got {start_value}/{end_value}"
            )

        if not 0.0 <= min_value <= 1.0:
            raise ValueError(
                "min_weight must be in [0,1], "
                f"got {min_value}"
            )

        if epoch_value <= start_value:
            value = 1.0

        elif epoch_value >= end_value:
            value = min_value

        else:
            fraction = (
                float(
                    epoch_value
                    - start_value
                )
                / float(
                    end_value
                    - start_value
                )
            )

            value = (
                1.0
                - (
                    1.0
                    - min_value
                )
                * fraction
            )

    return torch.tensor(
        float(value),
        device=ref_tensor.device,
        dtype=ref_tensor.dtype,
    )





def compute_field_residual_diffusion_loss(
    model,
    y_base,
    x_hist,
    residual_norm,
    output_mask,
    residual_stats,
    delta_flow_stats,
    delta_flow_true_target,
    max_min_list,
    h_diff_tensor,
    compute_full_metrics=True,
    t_override=None,
    noise_override=None,
    current_epoch=None,
):
    """
    RFV_Vonly_23核心训练目标：

        1. 标准P2-style weighted V-denoise

        2. multi-scale signed physical V-residual structure
           = full resolution
           + 2x2 masked spatial average
           + 4x4 masked spatial average

        3. normalized signed UKT transport auxiliary
           = total UKT + depth-band partial transports

    Structure辅助：
        - 直接监督signed physical DeltaV_pred vs DeltaV_true；
        - 全ocean参与监督；
        - UKT transport实际空间/垂向支撑区域适度增强；
        - timestep维度复用Flow的high-noise attenuation；
        - 不使用epoch annealing。

    Flow辅助：
        - timestep weighting：high-noise端线性退到弱非零floor；
        - epoch weighting：训练中后期退到弱anchor。

    current_epoch=None时只关闭Flow的epoch annealing，
    用于validation保持跨epoch验证loss尺度一致；
    Structure仍使用相同的timestep reliability weighting。

    V-x0 physical、UKT-section-V、CRPS、SSR和spread继续只做诊断。
    不增加第二生成模型、trajectory exposure、CFG、
    clip/clamp或post-hoc residual rescale。
    """

    model_ref = (
        model.module
        if hasattr(model, "module")
        else model
    )

    y_base = y_base.float()
    x_hist = x_hist.float()
    residual_norm = residual_norm.float()

    if (
        x_hist.ndim != 5
        or tuple(x_hist.shape[1:]) != (
            input_len, 157, 61, 105
        )
        or x_hist.size(0) != y_base.size(0)
    ):
        raise ValueError(
            f"Invalid x_hist condition: {tuple(x_hist.shape)}"
        )

    if (
        residual_norm.ndim != 5
        or residual_norm.size(2) != 39
    ):
        raise ValueError(
            "RFV_Vonly_23 residual_norm "
            "must be [B,T,39,H,W], "
            f"got {tuple(residual_norm.shape)}"
        )

    condition_mask5 = (
        mask5_from_output_mask(
            output_mask,
            y_base,
        )
    )

    v_mask5 = (
        mask5_from_output_mask(
            output_mask,
            residual_norm,
        )
    )

    history_mask5 = mask5_from_output_mask(
        output_mask,
        x_hist,
    )

    x_hist_model = (
        x_hist * history_mask5
        if mask_condition
        else x_hist
    )

    y_base_model = (
        y_base * condition_mask5
        if mask_condition
        else y_base
    )

    x0 = (
        residual_norm * v_mask5
        if use_ocean_mask_loss
        else residual_norm
    )

    batch_size_now = int(
        residual_norm.size(0)
    )

    if noise_override is None:
        noise = torch.randn_like(
            residual_norm
        )
    else:
        noise = noise_override.to(
            device=residual_norm.device,
            dtype=residual_norm.dtype,
        )

        if noise.shape != residual_norm.shape:
            raise ValueError(
                "noise_override shape mismatch: "
                f"noise={tuple(noise.shape)}, "
                f"residual={tuple(residual_norm.shape)}"
            )

    if mask_noise:
        noise = noise * v_mask5

    if t_override is None:
        t = sample_training_timesteps(
            batch_size_now=(
                batch_size_now
            ),
            timesteps=int(
                model_ref.timesteps
            ),
            target_device=(
                residual_norm.device
            ),
        )
    else:
        t = t_override.to(
            device=residual_norm.device,
            dtype=torch.long,
        )

        if tuple(t.shape) != (
            batch_size_now,
        ):
            raise ValueError(
                "t_override should be [B], "
                f"got={tuple(t.shape)}, "
                f"B={batch_size_now}"
            )

        if (
            int(t.min().item()) < 0
            or int(t.max().item())
            >= int(model_ref.timesteps)
        ):
            raise ValueError(
                "t_override out of range: "
                f"min/max="
                f"{int(t.min().item())}/"
                f"{int(t.max().item())}, "
                f"timesteps="
                f"{int(model_ref.timesteps)}"
            )

    # ---------------------------------------------------------
    # Standard q-state training only.
    #
    # 每个样本仅执行标准前向加噪：
    #     x_t = sqrt(alpha_bar_t) * x0
    #           + sqrt(1-alpha_bar_t) * noise
    #
    # 监督目标由prediction_type决定；x0模式直接监督真实标准化V残差。
    # 不再把model-generated reverse trajectory state送回训练。
    # ---------------------------------------------------------
    residual_t = model_ref.q_sample(
        x0=x0,
        t=t,
        noise=noise,
    )

    if use_ocean_mask_loss:
        residual_t = (
            residual_t * v_mask5
        )

    target = (
        model_ref.get_training_target(
            x0=x0,
            noise=noise,
            t=t,
            prediction_type=(
                prediction_type
            ),
        )
        .detach()
    )

    if model_ref.corrector_enabled:
        model_output, x0_corrected = model(
            residual_t=residual_t,
            t=t,
            y_base=y_base_model,
            x_hist=x_hist_model,
            prediction_type=prediction_type,
            return_corrector=True,
        )

        if x0_corrected.shape != x0.shape:
            raise RuntimeError(
                "Corrector x0 shape does not match "
                "true standardized residual"
            )

        if use_ocean_mask_loss:
            loss_corrector_per_sample = (
                _mean_square_with_mask_per_sample_5d(
                    x0_corrected.float()
                    - x0.detach().float(),
                    v_mask5,
                )
            )
        else:
            loss_corrector_per_sample = (
                x0_corrected.float()
                - x0.detach().float()
            ).square().flatten(1).mean(dim=1)

        loss_corrector = (
            loss_corrector_per_sample.mean()
        )

    else:
        # RFV29：只执行U-Net前向。
        # 不调用Corrector，也不计算Corrector V Loss。
        model_output = model(
            residual_t=residual_t,
            t=t,
            y_base=y_base_model,
            x_hist=x_hist_model,
            prediction_type=prediction_type,
            return_corrector=False,
        )

        x0_corrected = None

        loss_corrector = (
            model_output.new_zeros(())
        )

    if model_output.shape != target.shape:
        raise RuntimeError(
            "model_output/target shape mismatch: "
            f"{tuple(model_output.shape)} vs "
            f"{tuple(target.shape)}"
        )

    # ---------------------------------------------------------
    # 1. 标准V残差去噪raw MSE。
    #
    # prediction_type="x0"时，model_output直接预测真实标准化V残差。
    # 保留全海洋主监督与后续独立的Flow/structure辅助。
    # ---------------------------------------------------------
    v_model_error = (
        model_output - target
    )

    if use_ocean_mask_loss:
        loss_v_denoise_raw_per_sample = (
            _mean_square_with_mask_per_sample_5d(
                v_model_error,
                v_mask5,
            )
        )
    else:
        loss_v_denoise_raw_per_sample = (
            v_model_error ** 2
        ).flatten(1).mean(dim=1)

    loss_v_denoise_raw = (
        loss_v_denoise_raw_per_sample
        .mean()
    )

    # 保留统一命名，固定t验证继续使用同一个uniform ocean MSE。
    loss_v_denoise_uniform_raw_per_sample = (
        loss_v_denoise_raw_per_sample
    )

    loss_v_denoise_uniform_raw = (
        loss_v_denoise_raw
    )
    # ---------------------------------------------------------
    # 2. P2-style timestep weighting。
    #
    # P2只作用于主V-denoise objective；
    # signed Flow auxiliary不使用P2。
    # ---------------------------------------------------------
    p2_weight_per_sample = (
        build_p2_weight_by_t(
            model_ref=model_ref,
            t=t,
            ref_tensor=residual_norm,
            gamma=p2_gamma,
            k=p2_k,
        )
    )

    loss_v_denoise_weighted_per_sample = (
        p2_weight_per_sample
        * loss_v_denoise_raw_per_sample
    )

    loss_v_denoise = (
        loss_v_denoise_weighted_per_sample
        .mean()
    )

    # V32: 仅V去噪参与优化。保留必要的物理预报评价，完全跳过
    # 旧Structure/Flow辅助Loss、Z-score/SmoothL1与各类退火计算。
    if (
        lambda_flow == 0.0
        and lambda_v_structure == 0.0
        and not model_ref.corrector_enabled
    ):
        loss_energy = model_output.new_zeros(())
        energy_active_ratio = model_output.new_zeros(())
        energy_trigger_rate = model_output.new_zeros(())

        if lambda_energy > 0.0:
            with torch.cuda.amp.autocast(enabled=False):
                energy_x0, _ = model_ref.predict_x0_eps_from_model_output(
                    model_output=model_output.float(),
                    x_t=residual_t.float(),
                    t=t,
                    prediction_type=prediction_type,
                )
                energy_raw = (
                    denormalize_residual_norm(energy_x0, residual_stats).float()
                    * v_mask5.float()
                )
                delta_flow = compute_ukt_from_v_phys(
                    energy_raw, h_diff_tensor
                )
                q = delta_flow_stats["energy_q2d"].to(
                    device=delta_flow.device, dtype=torch.float32
                )
                s = delta_flow_stats["energy_s2d"].to(
                    device=delta_flow.device, dtype=torch.float32
                )
                excess = F.relu(
                    (delta_flow.abs() - q) / s.clamp_min(1.0)
                )
                active = (t <= energy_max_t).float().view(-1, 1)
                energy_active_ratio = active.mean().detach()
                loss_energy = (excess.square() * active).sum() / (
                    active.sum().clamp_min(1.0) * delta_flow.shape[1]
                )
                energy_trigger_rate = (
                    ((excess > 0.0).float() * active).sum() / (
                        active.sum().clamp_min(1.0) * delta_flow.shape[1]
                    )
                ).detach()

        loss = (
            float(lambda_v_denoise) * loss_v_denoise
            + float(lambda_energy) * loss_energy
        )

        with torch.no_grad():
            x0_pred, eps_pred = model_ref.predict_x0_eps_from_model_output(
                model_output=model_output.detach(),
                x_t=residual_t.detach(),
                t=t,
                prediction_type=prediction_type,
            )
            if use_ocean_mask_loss:
                x0_pred = x0_pred * v_mask5
            raw_pred = denormalize_residual_norm(
                x0_pred.float(), residual_stats,
            ) * v_mask5
            raw_true = denormalize_residual_norm(
                x0.detach().float(), residual_stats,
            ) * v_mask5
            v_base = anti_normalize_v_field(
                y_base.detach(), max_min_list,
            ).float() * v_mask5
            v_true = (v_base + raw_true) * v_mask5
            v_pred = (v_base + raw_pred) * v_mask5

            flow_true = compute_ukt_from_v_phys(v_true, h_diff_tensor)
            flow_base = compute_ukt_from_v_phys(v_base, h_diff_tensor)
            flow_pred = compute_ukt_from_v_phys(v_pred, h_diff_tensor)
            direct_flow = (flow_base - flow_true).abs().mean(dim=1)
            pred_flow = (flow_pred - flow_true).abs().mean(dim=1)
            flow_gain = direct_flow - pred_flow

            x0_err = _mean_abs_with_mask_per_sample_5d(
                x0_pred - x0, v_mask5,
            ) if use_ocean_mask_loss else (
                x0_pred - x0
            ).abs().flatten(1).mean(dim=1)
            x0_abs = _mean_abs_with_mask_per_sample_5d(
                x0, v_mask5,
            ).clamp_min(1e-6)
            raw_true_abs = _mean_abs_with_mask_per_sample_5d(
                raw_true, v_mask5,
            ).clamp_min(1e-6)
            raw_pred_abs = _mean_abs_with_mask_per_sample_5d(
                raw_pred, v_mask5,
            )
            raw_ratio = raw_pred_abs / raw_true_abs
            v_mae = _masked_v_mae_per_sample_5d(
                v_pred, v_true, output_mask,
            )
            section_mae = _ukt_section_v_mae_per_sample_5d(
                raw_pred, raw_true, h_diff_tensor,
            )
            direct_v = _masked_v_mae_5d(v_base, v_true, output_mask)
            pred_v = _masked_v_mae_5d(v_pred, v_true, output_mask)
            direct_section = _ukt_section_v_mae_5d(
                v_base, v_true, h_diff_tensor,
            )
            pred_section = _ukt_section_v_mae_5d(
                v_pred, v_true, h_diff_tensor,
            )
            zero = loss.detach().new_zeros(())
            metrics = {
                "loss": loss.detach(),
                "loss_energy": loss_energy.detach(),
                "energy_trigger_rate": energy_trigger_rate,
                "energy_active_ratio": energy_active_ratio,
                "loss_v_denoise": loss_v_denoise.detach(),
                "loss_v_denoise_raw": loss_v_denoise_raw.detach(),
                "loss_v_denoise_uniform_raw": loss_v_denoise_raw.detach(),
                "loss_v_x0_phys_diag": (
                    _mean_abs_with_mask_per_sample_5d(
                        raw_pred - raw_true, v_mask5,
                    ).mean()
                ),
                "loss_x0_norm": x0_err.mean(),
                "loss_ukt_section_v_diag": section_mae.mean(),
                "pred_v_mae": pred_v,
                "direct_v_mae": direct_v,
                "v_improve": direct_v - pred_v,
                "pred_section_mae": pred_section,
                "direct_section_mae": direct_section,
                "section_improve": direct_section - pred_section,
                "pred_flow_mae": pred_flow.mean(),
                "direct_flow_mae": direct_flow.mean(),
                "flow_improve": flow_gain.mean(),
                "residual_raw_abs_ratio": raw_ratio.mean(),
                "residual_norm_abs_ratio": (
                    _mean_abs_with_mask_per_sample_5d(
                        x0_pred, v_mask5,
                    ).mean() / x0_abs.mean().clamp_min(1e-6)
                ),
                "p2_weight_mean": p2_weight_per_sample.mean(),
                "p2_weight_min": p2_weight_per_sample.min(),
                "p2_weight_max": p2_weight_per_sample.max(),
                "p2_weight_per_sample": p2_weight_per_sample.detach(),
                "p2_v_denoise_weighted_per_sample": (
                    loss_v_denoise_weighted_per_sample.detach()
                ),
                "valid_t_per_sample": t.detach(),
                "valid_v_denoise_per_sample": (
                    loss_v_denoise_raw_per_sample.detach()
                ),
                "valid_v_x0_phys_per_sample": (
                    _mean_abs_with_mask_per_sample_5d(
                        raw_pred - raw_true, v_mask5,
                    )
                ),
                "valid_x0_rel_per_sample": x0_err / x0_abs,
                "valid_pred_flow_mae_per_sample": pred_flow,
                "valid_direct_flow_mae_per_sample": direct_flow,
                "valid_flow_improve_per_sample": flow_gain,
                "valid_flow_improve_rate_per_sample": (
                    flow_gain > 0.0
                ).float(),
                "valid_v_mae_per_sample": v_mae,
                "valid_section_mae_per_sample": section_mae,
                "valid_residual_raw_abs_ratio_per_sample": raw_ratio,
                "train_t_ge800_ratio": (t >= 800).float().mean(),
                "train_t_ge900_ratio": (t >= 900).float().mean(),
                "train_t_is_max_ratio": (
                    t == int(model_ref.timesteps) - 1
                ).float().mean(),
                "t_mean": t.float().mean(),
                "t_min": t.min(),
                "t_max": t.max(),
                "metric_level": "full" if compute_full_metrics else "simple",
            }
            if compute_full_metrics:
                metrics.update({
                    "target_rmse": (model_output.detach() - target).square().mean().sqrt(),
                    "x0_rel": (x0_err / x0_abs).mean(),
                    "eps_rmse": (eps_pred - noise).square().mean().sqrt(),
                    "out_abs_ocean": _mean_abs_with_mask_per_sample_5d(
                        model_output.detach(), v_mask5,
                    ).mean(),
                    "target_abs_ocean": _mean_abs_with_mask_per_sample_5d(
                        target, v_mask5,
                    ).mean(),
                })
        return loss, metrics

    # ---------------------------------------------------------
    # 3. 从当前model_output恢复可反传x0_pred。
    #
    # 与V13不同：
    #     这里绝不能对model_output执行detach，
    #     因为V14 Flow辅助目标必须沿
    #     Flow -> physical residual -> x0_pred -> model_output
    #     回传到同一个denoiser。
    #
    # residual_t本身不需要梯度，但也不对输出路径做任何clip、
    # clamp或post-hoc rescale。
    # ---------------------------------------------------------
    (
        x0_pred_active,
        eps_pred_active,
    ) = (
        model_ref.predict_x0_eps_from_model_output(
            model_output=model_output,
            x_t=residual_t,
            t=t,
            prediction_type=prediction_type,
        )
    )

    if use_ocean_mask_loss:
        x0_pred_active = (
            x0_pred_active * v_mask5
        )

    # ---------------------------------------------------------
    # 4. V16 signed UKT transport auxiliary。
    #
    # transport vector:
    #     component 0 = total UKT delta-flow
    #     component 1..K = depth-band partial transports
    #
    # 每个component都使用train split自己的逐lead std做尺度统一。
    # total与partial仍属于同一个Flow auxiliary，不新增第三个loss。
    # ---------------------------------------------------------
    residual_raw_pred_active = (
        denormalize_residual_norm(
            residual_norm=(
                x0_pred_active.float()
            ),
            residual_stats=residual_stats,
        )
        .float()
    )

    residual_raw_true_for_flow = (
        denormalize_residual_norm(
            residual_norm=x0.detach().float(),
            residual_stats=residual_stats,
        )
        .float()
    )

    v_mask5_float = v_mask5.to(
        dtype=torch.float32
    )

    residual_raw_pred_active = (
        residual_raw_pred_active
        * v_mask5_float
    )

    residual_raw_true_for_flow = (
        residual_raw_true_for_flow
        * v_mask5_float
    )

    # RFV29纯x0训练：
    # 当Structure和Flow权重均为0时，
    # 后续物理场与Flow计算只用于诊断，
    # 不参与梯度反向传播。
    if (
        float(lambda_v_structure) == 0.0
        and float(lambda_flow) == 0.0
    ):
        residual_raw_pred_active = (
            residual_raw_pred_active.detach()
        )

    # ---------------------------------------------------------
    # 4. V23 multi-scale signed physical V-residual structure loss。
    #
    # 主体始终直接监督：
    #     DeltaV_pred
    #     vs
    #     DeltaV_true
    #
    # 三个空间尺度：
    #     1. full resolution
    #     2. 2x2 masked spatial average
    #     3. 4x4 masked spatial average
    #
    # 每个尺度都保留signed residual，
    # 因此同时约束：
    #     空间结构
    #     垂向结构
    #     正负方向
    #     physical amplitude
    #
    # 全ocean始终参与监督；
    # UKT transport实际使用的空间支撑区域只做适度加权，
    # 不成为唯一监督区域。
    #
    # timestep weighting直接复用Flow auxiliary的
    # low/mid full -> high-noise linear decay -> weak floor定义，
    # 不再新设计另一套复杂schedule。
    #
    # 不增加SSIM/gradient/spectral/Fourier/correlation loss；
    # 不做clip/clamp/post-hoc residual rescale。
    # ---------------------------------------------------------
    structure_loss_dict = (
        compute_multiscale_signed_v_structure_loss(
            residual_raw_pred=(
                residual_raw_pred_active
            ),
            residual_raw_true=(
                residual_raw_true_for_flow
            ),
            ocean_mask5=v_mask5_float,
            scale_weights=(
                structure_scale_weights
            ),
            ukt_region_boost=(
                structure_ukt_region_boost
            ),
        )
    )

    loss_v_structure_raw_per_sample = (
        structure_loss_dict[
            "loss_per_sample"
        ]
    )

    loss_v_structure_scale_full_per_sample = (
        structure_loss_dict[
            "loss_scale_full_per_sample"
        ]
    )

    loss_v_structure_scale_2x_per_sample = (
        structure_loss_dict[
            "loss_scale_2x_per_sample"
        ]
    )

    loss_v_structure_scale_4x_per_sample = (
        structure_loss_dict[
            "loss_scale_4x_per_sample"
        ]
    )

    loss_v_structure_raw = (
        loss_v_structure_raw_per_sample
        .mean()
    )

    structure_reliability_weight_per_sample = (
        build_flow_reliability_weight_by_t(
            model_ref=model_ref,
            t=t,
            ref_tensor=residual_norm,
            high_noise_start_t=(
                flow_high_noise_start_t
            ),
            high_noise_end_t=(
                flow_high_noise_end_t
            ),
            high_noise_min_weight=(
                flow_high_noise_min_weight
            ),
        )
    )

    loss_v_structure_weighted_per_sample = (
        loss_v_structure_raw_per_sample
        * structure_reliability_weight_per_sample
    )

    loss_v_structure = (
        loss_v_structure_weighted_per_sample
        .mean()
    )

    # V31: 单一完整UKT总Flow监督；真实标签来自按sample_id索引的缓存。
    delta_flow_pred = compute_ukt_from_v_phys(
        residual_raw_pred_active.float(), h_diff_tensor
    )

    delta_flow_true = delta_flow_true_target.to(
        device=delta_flow_pred.device,
        dtype=delta_flow_pred.dtype,
    )

    if delta_flow_pred.shape != delta_flow_true.shape:
        raise RuntimeError(
            f"Flow label shape mismatch: pred={tuple(delta_flow_pred.shape)} "
            f"true={tuple(delta_flow_true.shape)}"
        )

    if not torch.isfinite(delta_flow_true).all():
        raise RuntimeError("Flow label contains NaN/Inf")

    delta_flow_mean = delta_flow_stats["mean_2d"].to(
        device=delta_flow_pred.device,
        dtype=torch.float32,
    )

    delta_flow_std = delta_flow_stats["std_2d"].to(
        device=delta_flow_pred.device,
        dtype=torch.float32,
    )

    if (
        tuple(delta_flow_mean.shape) != (1, output_len)
        or tuple(delta_flow_std.shape) != (1, output_len)
        or not torch.isfinite(delta_flow_mean).all()
        or not torch.isfinite(delta_flow_std).all()
        or bool((delta_flow_std <= 0).any().item())
    ):
        raise RuntimeError(
            "Invalid train-only lead-wise Flow mean/std"
        )

    # 统一采用Train逐Lead Z-score。
    # 缓存仍保存物理原始Flow订正值。
    # 预测端保留计算图，不detach。
    delta_flow_pred_norm = (
        delta_flow_pred.float()
        - delta_flow_mean
    ) / delta_flow_std

    delta_flow_true_norm = (
        delta_flow_true.float()
        - delta_flow_mean
    ) / delta_flow_std

    loss_flow_per_lead = F.smooth_l1_loss(
        delta_flow_pred_norm,
        delta_flow_true_norm,
        reduction="none",
    )

    loss_flow_total_per_lead = loss_flow_per_lead

    # 历史日志字段暂保留作兼容；V31不存在partial loss。
    loss_flow_partial_raw = loss_flow_per_lead.new_zeros(())

    transport_pred_norm = delta_flow_pred_norm.unsqueeze(-1)
    transport_true_norm = delta_flow_true_norm.unsqueeze(-1)

    # ---------------------------------------------------------
    # V22 lead weighting:
    # 只重分配transport auxiliary在12个forecast lead之间的关注度；
    # V-denoise仍保持原来的lead等权定义。
    #
    # flow_lead_weights由命令行给出，并在启动阶段强制mean=1，
    # 因此这里只改变lead priority，不改变Flow loss总体量级。
    # ---------------------------------------------------------
    flow_lead_weight_tensor = torch.as_tensor(
        flow_lead_weights,
        device=loss_flow_per_lead.device,
        dtype=loss_flow_per_lead.dtype,
    ).view(
        1,
        output_len,
    )

    loss_flow_per_sample_raw = (
        loss_flow_per_lead
        * flow_lead_weight_tensor
    ).mean(
        dim=1
    )

    loss_flow_raw = (
        loss_flow_per_sample_raw
        .mean()
    )

    loss_flow_total_raw = (
        loss_flow_total_per_lead
        .mean()
    )



    # ---------------------------------------------------------
    # timestep维度：
    # low/mid-noise保持完整；
    # high-noise逐渐退到弱非零floor。
    # ---------------------------------------------------------
    flow_reliability_weight_per_sample = (
        build_flow_reliability_weight_by_t(
            model_ref=model_ref,
            t=t,
            ref_tensor=residual_norm,
            high_noise_start_t=(
                flow_high_noise_start_t
            ),
            high_noise_end_t=(
                flow_high_noise_end_t
            ),
            high_noise_min_weight=(
                flow_high_noise_min_weight
            ),
        )
    )

    # ---------------------------------------------------------
    # epoch维度：
    # train时前期完整、后期弱化；
    # validation传current_epoch=None，因此固定为1。
    # ---------------------------------------------------------
    flow_epoch_weight = (
        build_flow_epoch_weight(
            current_epoch=current_epoch,
            start_epoch=(
                flow_epoch_anneal_start_epoch
            ),
            end_epoch=(
                flow_epoch_anneal_end_epoch
            ),
            min_weight=(
                flow_epoch_min_weight
            ),
            ref_tensor=residual_norm,
        )
    )

    loss_flow = (
        loss_flow_per_sample_raw
        * flow_reliability_weight_per_sample
    ).mean() * flow_epoch_weight



    contrib_v_denoise = (
        float(lambda_v_denoise)
        * loss_v_denoise
    )

    contrib_v_structure = (
        float(lambda_v_structure)
        * loss_v_structure
    )

    contrib_flow = (
        float(lambda_flow)
        * loss_flow
    )

    # 可选轻量诊断：对同一model_output求两项加权Loss的梯度。
    grad_v_norm = residual_norm.new_zeros(())
    grad_flow_norm = residual_norm.new_zeros(())
    grad_flow_cos = residual_norm.new_zeros(())

    if (
        enable_flow_gradient_audit
        and compute_full_metrics
        and current_epoch is not None
        and torch.is_grad_enabled()
        and float(lambda_flow) > 0.0
    ):
        grad_v = torch.autograd.grad(
            contrib_v_denoise,
            model_output,
            retain_graph=True,
        )[0].detach().float()

        grad_flow = torch.autograd.grad(
            contrib_flow,
            model_output,
            retain_graph=True,
        )[0].detach().float()

        grad_v_norm = grad_v.norm()
        grad_flow_norm = grad_flow.norm()

        grad_flow_cos = torch.sum(
            grad_v * grad_flow
        ) / (
            grad_v_norm * grad_flow_norm + 1e-12
        )

    # ---------------------------------------------------------
    # Corrector Flow Loss。
    # RFV29关闭Corrector时，完全跳过相关计算。
    # ---------------------------------------------------------
    if model_ref.corrector_enabled:
        corrected_raw = (
            denormalize_residual_norm(
                residual_norm=(
                    x0_corrected.float()
                ),
                residual_stats=residual_stats,
            )
            .float()
            * v_mask5_float
        )

        corrected_delta_flow = (
            compute_ukt_from_v_phys(
                v_phys=corrected_raw,
                h_diff_tensor=h_diff_tensor,
            )
        )

        if (
            corrected_delta_flow.shape
            != delta_flow_true.shape
        ):
            raise RuntimeError(
                "Corrector total Flow shape mismatch"
            )

        loss_corrector_flow = (
            (
                (
                    corrected_delta_flow
                    - delta_flow_true.detach()
                )
                / delta_flow_std.clamp_min(1e-6)
            )
            .square()
            .mean()
        )

        contrib_corrector_v = (
            float(lambda_corrector_v)
            * loss_corrector
        )

        contrib_corrector_flow = (
            float(lambda_corrector_flow)
            * loss_corrector_flow
        )

    else:
        # RFV29：Corrector不参与任何训练损失。
        corrected_delta_flow = None

        loss_corrector_flow = (
            model_output.new_zeros(())
        )

        contrib_corrector_v = (
            model_output.new_zeros(())
        )

        contrib_corrector_flow = (
            model_output.new_zeros(())
        )

    contrib_corrector = (
        contrib_corrector_v
        + contrib_corrector_flow
    )

    loss = (
        contrib_v_denoise
        + contrib_v_structure
        + contrib_flow
        + contrib_corrector
    )
    # ---------------------------------------------------------
    # 5. 后续V/section/Flow指标全部进入诊断分支。
    # 从这里开始detach，避免diagnostic-only计算额外保留反向图。
    # ---------------------------------------------------------
    x0_pred = (
        x0_pred_active.detach()
    )

    eps_pred = (
        eps_pred_active.detach()
    )

    residual_raw_pred = (
        residual_raw_pred_active.detach()
    )

    residual_raw_true = (
        residual_raw_true_for_flow.detach()
    )

    if use_ocean_mask_loss:
        loss_x0_norm_per_sample = (
            _mean_abs_with_mask_per_sample_5d(
                x0_pred - x0,
                v_mask5,
            )
        )
    else:
        loss_x0_norm_per_sample = (
            x0_pred - x0
        ).abs().flatten(1).mean(dim=1)

    loss_x0_norm = (
        loss_x0_norm_per_sample.mean()
    )

    # ---------------------------------------------------------
    # V-x0 physical与section-V继续只保留诊断。
    # ---------------------------------------------------------
    # ---------------------------------------------------------
    # V-x0 physical：
    # 只保留诊断。
    # 不使用SNR weighting。
    # 不进入训练总loss。
    # ---------------------------------------------------------
    if use_ocean_mask_loss:
        loss_v_x0_phys_per_sample = (
            _mean_abs_with_mask_per_sample_5d(
                residual_raw_pred
                - residual_raw_true,
                v_mask5,
            )
        )
    else:
        loss_v_x0_phys_per_sample = (
            residual_raw_pred
            - residual_raw_true
        ).abs().flatten(1).mean(dim=1)

    loss_v_x0_phys_diag = (
        loss_v_x0_phys_per_sample
        .mean()
    )

    # 为兼容原有日志字段名：
    # raw表示未做任何SNR attenuation的V-x0 physical MAE。
    # RFV_Vonly_8中它与diag完全相同，
    # 且二者均不进入训练总loss。
    loss_v_x0_phys_raw = (
        loss_v_x0_phys_diag
    )

    # UKT-section-V继续保持diagnostic-only。
    loss_section_per_sample = (
        _ukt_section_v_mae_per_sample_5d(
            residual_raw_pred,
            residual_raw_true,
            h_diff_tensor,
        )
    )

    loss_ukt_section_v = (
        loss_section_per_sample.mean()
    )

    v_base_phys = anti_normalize_v_field(
        field_norm=y_base,
        max_min_list=max_min_list,
    ).float()

    v_true_phys = (
        v_base_phys
        + residual_raw_true
    )

    v_pred_phys = (
        v_base_phys
        + residual_raw_pred
    )

    v_mask_phys = (
        v_mask5.expand_as(
            v_base_phys
        )
    )

    v_base_phys = (
        v_base_phys * v_mask_phys
    )

    v_true_phys = (
        v_true_phys * v_mask_phys
    )

    v_pred_phys = (
        v_pred_phys * v_mask_phys
    )

    flow_true = compute_ukt_from_v_phys(
        v_true_phys,
        h_diff_tensor,
    )

    flow_base = compute_ukt_from_v_phys(
        v_base_phys,
        h_diff_tensor,
    )

    flow_pred = compute_ukt_from_v_phys(
        v_pred_phys,
        h_diff_tensor,
    )

    # ---------------------------------------------------------
    # V14训练总loss已在上方由
    #     P2 V-denoise + normalized signed lead-wise Flow
    # 构造完成。
    # 这里开始的完整V/section/Flow计算全部只用于诊断。
    # ---------------------------------------------------------

    direct_v_mae = (
        _masked_v_mae_5d(
            v_base_phys,
            v_true_phys,
            output_mask,
        )
    )

    pred_v_mae = (
        _masked_v_mae_5d(
            v_pred_phys,
            v_true_phys,
            output_mask,
        )
    )

    direct_section_mae = (
        _ukt_section_v_mae_5d(
            v_base_phys,
            v_true_phys,
            h_diff_tensor,
        )
    )

    pred_section_mae = (
        _ukt_section_v_mae_5d(
            v_pred_phys,
            v_true_phys,
            h_diff_tensor,
        )
    )

    direct_flow_mae_per_sample = (
        flow_base - flow_true
    ).abs().mean(dim=1)

    pred_flow_mae_per_sample = (
        flow_pred - flow_true
    ).abs().mean(dim=1)

    flow_improve_per_sample = (
        direct_flow_mae_per_sample
        - pred_flow_mae_per_sample
    )

    x0_abs_per_sample = (
        _mean_abs_with_mask_per_sample_5d(
            x0,
            v_mask5,
        )
        .clamp_min(1e-6)
    )

    x0_rel_per_sample = (
        loss_x0_norm_per_sample
        / x0_abs_per_sample
    )

    raw_true_abs_per_sample = (
        _mean_abs_with_mask_per_sample_5d(
            residual_raw_true,
            v_mask5,
        )
        .clamp_min(1e-6)
    )

    raw_pred_abs_per_sample = (
        _mean_abs_with_mask_per_sample_5d(
            residual_raw_pred,
            v_mask5,
        )
    )

    raw_ratio_per_sample = (
        raw_pred_abs_per_sample
        / raw_true_abs_per_sample
    )

    v_mae_per_sample = (
        _masked_v_mae_per_sample_5d(
            v_pred_phys,
            v_true_phys,
            output_mask,
        )
    )

    # ---------------------------------------------------------
    # V26动态Corrector诊断。
    #
    # 只监测真正可训练的修正量、
    # Corrector修正前后的总UKT Flow MAE。
    # 不再存在固定先验与学习分支的分解。
    # ---------------------------------------------------------
    with torch.no_grad():

        raw_flow_mae = (
            delta_flow_pred.detach()
            - delta_flow_true.detach()
        ).abs().mean()

        corrector_x0_mse_before = (
            _mean_square_with_mask_per_sample_5d(
                (
                    x0_pred_active.detach()
                    - x0.detach()
                ).float(),
                v_mask5,
            ).mean()
        )

        if model_ref.corrector_enabled:

            mask_diag = (
                v_mask5.to(
                    dtype=x0_corrected.dtype
                )
                .expand_as(x0_corrected)
            )

            total_delta_diag = (
                x0_corrected.detach()
                - x0_pred_active.detach()
            ) * mask_diag

            valid_count = (
                mask_diag.sum().clamp_min(1.0)
            )

            corrector_total_abs_diag = (
                total_delta_diag.abs().sum()
                / valid_count
            )

            corrected_flow_mae = (
                corrected_delta_flow.detach()
                - delta_flow_true.detach()
            ).abs().mean()

            corrector_x0_mse_after = (
                loss_corrector.detach()
            )

        else:
            # 无Corrector时，不进行修正诊断。
            corrector_total_abs_diag = (
                model_output.new_zeros(())
            )

            corrected_flow_mae = (
                raw_flow_mae
            )

            corrector_x0_mse_after = (
                corrector_x0_mse_before
            )

    metrics = {
        "loss": loss.detach(),

        "corrector_learned_abs": (
            corrector_total_abs_diag.detach()
        ),

        "corrector_flow_mae_before": (
            raw_flow_mae.detach()
        ),

        "corrector_flow_mae_after": (
            corrected_flow_mae.detach()
        ),

        "loss_corrector_flow": (
            loss_corrector_flow.detach()
        ),

        "contrib_corrector_flow": (
            contrib_corrector_flow.detach()
        ),

        "contrib_corrector_v": (
            contrib_corrector_v.detach()
        ),

        "loss_corrector": (
            loss_corrector.detach()
        ),

        "contrib_corrector": (
            contrib_corrector.detach()
        ),

        "corrector_delta_abs": (
            corrector_total_abs_diag.detach()
        ),

        "corrector_x0_mse_before": (
            corrector_x0_mse_before.detach()
        ),

        "corrector_x0_mse_after": (
            corrector_x0_mse_after.detach()
        ),

        # RFV_Vonly_16 active objectives：
        #   1. 标准P2-weighted V-denoise
        #   2. total UKT + depth-band partial transport auxiliary，
        #      同时进行timestep和epoch弱化
        "loss_v_denoise": (
            loss_v_denoise.detach()
        ),

        "loss_v_denoise_uniform_raw": (
            loss_v_denoise_uniform_raw.detach()
        ),

        "loss_v_structure": (
            loss_v_structure.detach()
        ),

        "loss_v_structure_raw": (
            loss_v_structure_raw.detach()
        ),

        "loss_v_structure_scale_full": (
            loss_v_structure_scale_full_per_sample
            .mean()
            .detach()
        ),

        "loss_v_structure_scale_2x": (
            loss_v_structure_scale_2x_per_sample
            .mean()
            .detach()
        ),

        "loss_v_structure_scale_4x": (
            loss_v_structure_scale_4x_per_sample
            .mean()
            .detach()
        ),

        "structure_reliability_weight_mean": (
            structure_reliability_weight_per_sample
            .mean()
            .detach()
        ),

        "structure_reliability_weight_min": (
            structure_reliability_weight_per_sample
            .min()
            .detach()
        ),

        "structure_reliability_weight_max": (
            structure_reliability_weight_per_sample
            .max()
            .detach()
        ),

        "loss_flow": (
            loss_flow.detach()
        ),

        "loss_flow_raw": (
            loss_flow_raw.detach()
        ),

        "loss_flow_total_raw": (
            loss_flow_total_raw.detach()
        ),

        "loss_flow_partial_raw": (
            loss_flow_partial_raw.detach()
        ),

        "contrib_v_denoise": (
            contrib_v_denoise.detach()
        ),

        "contrib_v_structure": (
            contrib_v_structure.detach()
        ),

        "contrib_flow": (
            contrib_flow.detach()
        ),

        "v_structure_contrib_share": (
            contrib_v_structure.detach()
            / (
                loss.detach()
                + 1e-12
            )
        ),

        "flow_contrib_share": (
            contrib_flow.detach()
            / (
                loss.detach()
                + 1e-12
            )
        ),

        "flow_reliability_weight_mean": (
            flow_reliability_weight_per_sample
            .mean()
            .detach()
        ),

        "flow_reliability_weight_min": (
            flow_reliability_weight_per_sample
            .min()
            .detach()
        ),

        "flow_reliability_weight_max": (
            flow_reliability_weight_per_sample
            .max()
            .detach()
        ),

        "flow_epoch_weight": (
            flow_epoch_weight.detach()
        ),

        "grad_v_denoise_norm": grad_v_norm.detach(),

        "grad_flow_norm": grad_flow_norm.detach(),

        "grad_flow_cosine": grad_flow_cos.detach(),

        "transport_component_norm_mae": (
            (
                transport_pred_norm
                - transport_true_norm
            )
            .abs()
            .mean()
            .detach()
        ),

        "delta_flow_norm_mae": (
            (
                delta_flow_pred_norm
                - delta_flow_true_norm
            )
            .abs()
            .mean()
            .detach()
        ),
        "loss_v_denoise_raw": (
            loss_v_denoise_raw.detach()
        ),
        "p2_weight_mean": (
            p2_weight_per_sample.mean().detach()
        ),
        "p2_weight_min": (
            p2_weight_per_sample.min().detach()
        ),
        "p2_weight_max": (
            p2_weight_per_sample.max().detach()
        ),
        "loss_v_x0_phys_diag": (
            loss_v_x0_phys_diag.detach()
        ),
        "loss_v_x0_phys_raw": (
            loss_v_x0_phys_raw.detach()
        ),

        # 只用于诊断，不参与总loss。
        "loss_x0_norm": (
            loss_x0_norm.detach()
        ),
        "loss_ukt_section_v_diag": (
            loss_ukt_section_v.detach()
        ),



        "pred_v_mae": (
            pred_v_mae.detach()
        ),
        "direct_v_mae": (
            direct_v_mae.detach()
        ),
        "v_improve": (
            direct_v_mae
            - pred_v_mae
        ).detach(),

        "pred_section_mae": (
            pred_section_mae.detach()
        ),
        "direct_section_mae": (
            direct_section_mae.detach()
        ),
        "section_improve": (
            direct_section_mae
            - pred_section_mae
        ).detach(),

        "pred_flow_mae": (
            pred_flow_mae_per_sample
            .mean()
            .detach()
        ),
        "direct_flow_mae": (
            direct_flow_mae_per_sample
            .mean()
            .detach()
        ),
        "flow_improve": (
            flow_improve_per_sample
            .mean()
            .detach()
        ),

        "residual_norm_abs_ratio": (
            _safe_ratio(
                _mean_abs_with_mask_per_sample_5d(
                    x0_pred,
                    v_mask5,
                ).mean(),
                _mean_abs_with_mask_per_sample_5d(
                    x0,
                    v_mask5,
                ).mean(),
            ).detach()
        ),

        "residual_raw_abs_ratio": (
            raw_ratio_per_sample
            .mean()
            .detach()
        ),



        "p2_weight_per_sample": (
            p2_weight_per_sample.detach()
        ),

        "p2_v_denoise_weighted_per_sample": (
            loss_v_denoise_weighted_per_sample
            .detach()
        ),



        "valid_t_per_sample": t.detach(),
        # 固定t验证中的v_denoise继续使用uniform ocean MSE，
        # 保持与V14及不同UKT-sensitive配置之间可直接比较。
        "valid_v_denoise_per_sample": (
            loss_v_denoise_uniform_raw_per_sample
            .detach()
        ),
        "valid_v_x0_phys_per_sample": (
            loss_v_x0_phys_per_sample
            .detach()
        ),
        "valid_x0_rel_per_sample": (
            x0_rel_per_sample.detach()
        ),
        "valid_pred_flow_mae_per_sample": (
            pred_flow_mae_per_sample.detach()
        ),
        "valid_direct_flow_mae_per_sample": (
            direct_flow_mae_per_sample.detach()
        ),
        "valid_flow_improve_per_sample": (
            flow_improve_per_sample
            .detach()
        ),
        "valid_flow_improve_rate_per_sample": (
            flow_improve_per_sample
            > 0.0
        ).float().detach(),
        "valid_v_mae_per_sample": (
            v_mae_per_sample.detach()
        ),
        "valid_section_mae_per_sample": (
            loss_section_per_sample
            .detach()
        ),
        "valid_residual_raw_abs_ratio_per_sample": (
            raw_ratio_per_sample
            .detach()
        ),

        "train_t_ge800_ratio": (
            (t >= 800)
            .float()
            .mean()
            .detach()
        ),
        "train_t_ge900_ratio": (
            (t >= 900)
            .float()
            .mean()
            .detach()
        ),
        "train_t_is_max_ratio": (
            (
                t
                == int(model_ref.timesteps)
                - 1
            )
            .float()
            .mean()
            .detach()
        ),

        "metric_level": "simple",
        "t_mean": (
            t.float().mean().detach()
        ),
        "t_min": t.min().detach(),
        "t_max": t.max().detach(),
    }

    if not compute_full_metrics:
        return loss, metrics

    with torch.no_grad():
        if use_ocean_mask_loss:
            target_rmse = torch.sqrt(
                _mean_square_with_mask_per_sample_5d(
                    model_output - target,
                    v_mask5,
                )
                .mean()
                .clamp_min(1e-12)
            )

            eps_rmse = torch.sqrt(
                _mean_square_with_mask_per_sample_5d(
                    eps_pred - noise,
                    v_mask5,
                )
                .mean()
                .clamp_min(1e-12)
            )
        else:
            target_rmse = torch.sqrt(
                (
                    (model_output - target) ** 2
                )
                .mean()
                .clamp_min(1e-12)
            )

            eps_rmse = torch.sqrt(
                (
                    (eps_pred - noise) ** 2
                )
                .mean()
                .clamp_min(1e-12)
            )

        metrics.update(
            {
                "metric_level": "full",

                "target_rmse": (
                    target_rmse.detach()
                ),
                "x0_rel": (
                    loss_x0_norm
                    / _mean_abs_with_mask_per_sample_5d(
                        x0,
                        v_mask5,
                    )
                    .mean()
                    .clamp_min(1e-6)
                ).detach(),
                "eps_rmse": (
                    eps_rmse.detach()
                ),

                "out_abs_ocean": (
                    _mean_abs_with_mask_per_sample_5d(
                        model_output,
                        v_mask5,
                    )
                    .mean()
                    .detach()
                ),
                "target_abs_ocean": (
                    _mean_abs_with_mask_per_sample_5d(
                        target,
                        v_mask5,
                    )
                    .mean()
                    .detach()
                ),
                "x0_abs_ocean": (
                    _mean_abs_with_mask_per_sample_5d(
                        x0,
                        v_mask5,
                    )
                    .mean()
                    .detach()
                ),
                "xt_abs_ocean": (
                    _mean_abs_with_mask_per_sample_5d(
                        residual_t,
                        v_mask5,
                    )
                    .mean()
                    .detach()
                ),
                "noise_abs_ocean": (
                    _mean_abs_with_mask_per_sample_5d(
                        noise,
                        v_mask5,
                    )
                    .mean()
                    .detach()
                ),

                "out_abs_land": (
                    land_mean_abs(
                        model_output,
                        output_mask,
                    ).detach()
                ),
                "target_abs_land": (
                    land_mean_abs(
                        target,
                        output_mask,
                    ).detach()
                ),
                "x0_abs_land": (
                    land_mean_abs(
                        x0,
                        output_mask,
                    ).detach()
                ),
                "xt_abs_land": (
                    land_mean_abs(
                        residual_t,
                        output_mask,
                    ).detach()
                ),
                "noise_abs_land": (
                    land_mean_abs(
                        noise,
                        output_mask,
                    ).detach()
                ),

                "finite_out": (
                    finite_ratio(
                        model_output
                    ).detach()
                ),
                "finite_target": (
                    finite_ratio(
                        target
                    ).detach()
                ),
                "finite_x0": (
                    finite_ratio(
                        x0
                    ).detach()
                ),
                "finite_xt": (
                    finite_ratio(
                        residual_t
                    ).detach()
                ),
            }
        )

    return loss, metrics






def metric_float(metrics, key, default=0.0):
    value = metrics.get(key, default)
    if torch.is_tensor(value):
        return float(value.detach().float().mean().item())
    return float(value)



TRAIN_T_AUDIT_KEYS = [
    "train_t_ge800_ratio",
    "train_t_ge900_ratio",
    "train_t_is_max_ratio",
]


def new_train_t_audit_accum():
    return {
        **{
            key: 0.0
            for key in TRAIN_T_AUDIT_KEYS
        },
        "count": 0.0,
    }


def add_train_t_audit_accum(
    accum,
    metrics,
    sample_count,
):
    sample_count = float(sample_count)

    for key in TRAIN_T_AUDIT_KEYS:
        accum[key] += (
            metric_float(metrics, key)
            * sample_count
        )

    accum["count"] += sample_count


def reduce_train_t_audit_accum(accum):
    values = [
        float(accum[key])
        for key in TRAIN_T_AUDIT_KEYS
    ]

    values.append(
        float(accum["count"])
    )

    tensor = torch.tensor(
        values,
        dtype=torch.float64,
        device=device,
    )

    if is_dist_avail_and_initialized():
        dist.all_reduce(
            tensor,
            op=dist.ReduceOp.SUM,
        )

    count = float(
        tensor[-1].item()
    )

    count_safe = max(
        count,
        1.0,
    )

    out = {
        key: float(tensor[idx].item())
        / count_safe
        for idx, key in enumerate(
            TRAIN_T_AUDIT_KEYS
        )
    }

    out["count"] = count

    return out


def format_train_t_audit(
    epoch,
    stats,
):
    return (
        "[train_t_sampling] "
        f"epoch={epoch} "
        f"samples={int(stats['count'])} "
        "mode=uniform "
        f"t_ge800="
        f"{stats['train_t_ge800_ratio']:.4f} "
        f"t_ge900="
        f"{stats['train_t_ge900_ratio']:.4f} "
        f"t_is_max="
        f"{stats['train_t_is_max_ratio']:.4f}"
    )

def new_p2_bin_accum():
    return {
        bin_name: {
            "count": 0.0,
            "weight_sum": 0.0,
            "raw_vden_sum": 0.0,
            "weighted_vden_sum": 0.0,
        }
        for bin_name, _, _ in VALID_T_BIN_SPECS
    }


def add_p2_bin_accum(
    accum,
    metrics,
):
    t_cpu = (
        metrics["valid_t_per_sample"]
        .detach()
        .cpu()
        .long()
        .view(-1)
    )

    weight_cpu = (
        metrics["p2_weight_per_sample"]
        .detach()
        .cpu()
        .float()
        .view(-1)
    )

    raw_cpu = (
        metrics["valid_v_denoise_per_sample"]
        .detach()
        .cpu()
        .float()
        .view(-1)
    )

    weighted_cpu = (
        metrics["p2_v_denoise_weighted_per_sample"]
        .detach()
        .cpu()
        .float()
        .view(-1)
    )

    for sample_idx, t_value in enumerate(
        t_cpu.tolist()
    ):
        for bin_name, t_min, t_max in (
            VALID_T_BIN_SPECS
        ):
            if int(t_min) <= int(t_value) <= int(t_max):
                accum[bin_name]["count"] += 1.0
                accum[bin_name]["weight_sum"] += float(
                    weight_cpu[sample_idx].item()
                )
                accum[bin_name]["raw_vden_sum"] += float(
                    raw_cpu[sample_idx].item()
                )
                accum[bin_name]["weighted_vden_sum"] += float(
                    weighted_cpu[sample_idx].item()
                )
                break


def reduce_p2_bin_accum(
    accum,
):
    values = []

    for bin_name, _, _ in VALID_T_BIN_SPECS:
        for key in [
            "count",
            "weight_sum",
            "raw_vden_sum",
            "weighted_vden_sum",
        ]:
            values.append(
                float(accum[bin_name][key])
            )

    tensor = torch.tensor(
        values,
        dtype=torch.float64,
        device=device,
    )

    if is_dist_avail_and_initialized():
        dist.all_reduce(
            tensor,
            op=dist.ReduceOp.SUM,
        )

    result = {}
    offset = 0
    total_weighted = 0.0

    for bin_name, _, _ in VALID_T_BIN_SPECS:
        count = float(
            tensor[offset].item()
        )
        weight_sum = float(
            tensor[offset + 1].item()
        )
        raw_sum = float(
            tensor[offset + 2].item()
        )
        weighted_sum = float(
            tensor[offset + 3].item()
        )
        offset += 4

        count_safe = max(
            count,
            1.0,
        )

        result[bin_name] = {
            "count": count,
            "weight_mean": (
                weight_sum / count_safe
            ),
            "raw_vden": (
                raw_sum / count_safe
            ),
            "weighted_vden": (
                weighted_sum / count_safe
            ),
            "weighted_sum": (
                weighted_sum
            ),
        }

        total_weighted += (
            weighted_sum
        )

    total_weighted_safe = max(
        abs(total_weighted),
        1e-12,
    )

    for bin_name, _, _ in VALID_T_BIN_SPECS:
        result[
            bin_name
        ][
            "weighted_share"
        ] = (
            result[
                bin_name
            ][
                "weighted_sum"
            ]
            / total_weighted_safe
        )

    return result


def print_p2_bin_stats(
    epoch,
    stats,
):
    if not is_main_process():
        return

    for bin_name, _, _ in VALID_T_BIN_SPECS:
        cur = stats[
            bin_name
        ]

        print(
            "[p2_train_t_bin] "
            f"epoch={int(epoch)} "
            f"bin={bin_name} "
            f"samples={int(cur['count'])} "
            f"weight_mean="
            f"{cur['weight_mean']:.4f} "
            f"raw_vden="
            f"{cur['raw_vden']:.4e} "
            f"weighted_vden="
            f"{cur['weighted_vden']:.4e} "
            f"weighted_share="
            f"{cur['weighted_share']:.4f}",
            flush=True,
        )



def make_quarter_log_batch_set(total_batches):
    """
    生成每个 epoch 内需要复杂日志的位置。

    包括:
        0%
        25%
        50%
        75%
        100% 附近最后一个 batch

    例如 total_batches=253:
        {0, 63, 126, 189, 252}
    """
    total_batches = int(total_batches)
    if total_batches <= 0:
        return set()

    last = total_batches - 1
    points = {
        0,
        int(round(last * 0.25)),
        int(round(last * 0.50)),
        int(round(last * 0.75)),
        last,
    }

    points = {max(0, min(last, int(x))) for x in points}
    return points

def should_print_simple_log(
    batch_idx,
    total_batches,
):
    """
    判断当前batch是否打印simple日志并更新tqdm描述。

    打印位置:
        1. 第一个batch；
        2. 每隔log_every个batch；
        3. 最后一个batch。
    """
    batch_idx = int(batch_idx)
    total_batches = int(total_batches)

    if total_batches <= 0:
        return False

    return (
        batch_idx == 0
        or (batch_idx + 1) % int(log_every) == 0
        or batch_idx == total_batches - 1
    )
def format_step_metrics_simple(prefix, metrics):
    return (
        f"{prefix}_simple "
        f"loss={metric_float(metrics, 'loss'):.4e} "
        f"ukt_flow12_smoothl1_sv={metric_float(metrics, 'old_ukt_flow_loss'):.4e} "
        f"ukt_flow_contrib={metric_float(metrics, 'old_ukt_flow_contrib'):.4e} "
        f"ukt_flow_mae_m3s={metric_float(metrics, 'old_ukt_flow_mae'):.4e} "
        f"ukt_flow_bias_m3s={metric_float(metrics, 'old_ukt_flow_bias'):.4e} "
        f"ukt_v23_mse_diag={metric_float(metrics, 'old_ukt_mse'):.4e} "
        f"ukt_v12_mse={metric_float(metrics, 'old_ukt_v12_mse'):.4e} "
        f"ukt_v12_contrib={metric_float(metrics, 'old_ukt_v12_contrib'):.4e} "
        f"energy_loss/trigger="
        f"{metric_float(metrics, 'loss_energy'):.4e}/"
        f"{metric_float(metrics, 'energy_trigger_rate'):.3f} "
        f"diff_mse={metric_float(metrics, 'diffusion_loss'):.4e} "
        f"ddim_center_raw/contrib/active="
        f"{metric_float(metrics, 'ddim_center_loss_raw'):.3e}/"
        f"{metric_float(metrics, 'ddim_center_contrib'):.3e}/"
        f"{metric_float(metrics, 'ddim_center_active'):.0f} "
        f"ddim_center_abs/bias_m3s="
        f"{metric_float(metrics, 'ddim_center_abs_m3s'):.3e}/"
        f"{metric_float(metrics, 'ddim_center_bias_m3s'):.3e} "
        f"ddim_amplitude_raw/contrib/trigger="
        f"{metric_float(metrics, 'ddim_amplitude_loss_raw'):.3e}/"
        f"{metric_float(metrics, 'ddim_amplitude_contrib'):.3e}/"
        f"{metric_float(metrics, 'ddim_amplitude_trigger_rate'):.3f} "
        f"corr_mse/weighted="
        f"{metric_float(metrics, 'loss_corrector'):.3e}/"
        f"{metric_float(metrics, 'contrib_corrector'):.3e} "
        f"corr_delta="
        f"{metric_float(metrics, 'corrector_delta_abs'):.3e} "
        f"corr_V/Flow="
        f"{metric_float(metrics, 'loss_corrector'):.3e}/"
        f"{metric_float(metrics, 'loss_corrector_flow'):.3e} "
        f"corr_Flow_mae_before/after="
        f"{metric_float(metrics, 'corrector_flow_mae_before'):.3e}/"
        f"{metric_float(metrics, 'corrector_flow_mae_after'):.3e} "
        f"vden_raw/p2="
        f"{metric_float(metrics, 'loss_v_denoise_uniform_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_v_denoise'):.3e} "
        f"vstruct_raw/w="
        f"{metric_float(metrics, 'loss_v_structure_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_v_structure'):.3e} "
        f"vstruct_scales="
        f"{metric_float(metrics, 'loss_v_structure_scale_full'):.3e}/"
        f"{metric_float(metrics, 'loss_v_structure_scale_2x'):.3e}/"
        f"{metric_float(metrics, 'loss_v_structure_scale_4x'):.3e} "
        f"vstruct_tw="
        f"{metric_float(metrics, 'structure_reliability_weight_mean'):.2f} "
        f"vstruct_share="
        f"{metric_float(metrics, 'v_structure_contrib_share'):.2f} "
        f"flow_total/raw/w="
        f"{metric_float(metrics, 'loss_flow_total_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_flow_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_flow'):.3e} "
        f"flow_share="
        f"{metric_float(metrics, 'flow_contrib_share'):.2f} "
        f"flow_tw/ew="
        f"{metric_float(metrics, 'flow_reliability_weight_mean'):.2f}/"
        f"{metric_float(metrics, 'flow_epoch_weight'):.2f} "
        f"diag_vx0="
        f"{metric_float(metrics, 'loss_v_x0_phys_diag'):.3e} "
        f"p2w="
        f"{metric_float(metrics, 'p2_weight_mean'):.3f} "
        f"v_imp="
        f"{metric_float(metrics, 'v_improve'):.2e} "
        f"flow_imp="
        f"{metric_float(metrics, 'flow_improve'):.2e} "
        f"t={int(metric_float(metrics, 't_min'))}/"
        f"{metric_float(metrics, 't_mean'):.0f}/"
        f"{int(metric_float(metrics, 't_max'))}"
    )

def format_step_metrics(prefix, metrics):
    if lambda_flow == 0.0 and lambda_v_structure == 0.0:
        return (
            f"{prefix} "
            f"loss={metric_float(metrics, 'loss'):.4e} "
            f"ukt_flow12_smoothl1_sv={metric_float(metrics, 'old_ukt_flow_loss'):.4e} "
            f"ukt_flow_mae_m3s={metric_float(metrics, 'old_ukt_flow_mae'):.4e} "
            f"ukt_flow_bias_m3s={metric_float(metrics, 'old_ukt_flow_bias'):.4e} "
            f"ukt_v23_mse_diag={metric_float(metrics, 'old_ukt_mse'):.4e} "
            f"nonv_mse u/temp/salt/ssh="
            f"{metric_float(metrics, 'old_ukt_u_mse_diag'):.3e}/"
            f"{metric_float(metrics, 'old_ukt_temp_mse_diag'):.3e}/"
            f"{metric_float(metrics, 'old_ukt_salt_mse_diag'):.3e}/"
            f"{metric_float(metrics, 'old_ukt_ssh_mse_diag'):.3e} "
            f"diff_mse={metric_float(metrics, 'diffusion_loss'):.4e} "
            f"ddim_center_raw/contrib/active="
            f"{metric_float(metrics, 'ddim_center_loss_raw'):.3e}/"
            f"{metric_float(metrics, 'ddim_center_contrib'):.3e}/"
            f"{metric_float(metrics, 'ddim_center_active'):.0f} "
            f"ddim_center_abs/bias_m3s="
            f"{metric_float(metrics, 'ddim_center_abs_m3s'):.3e}/"
            f"{metric_float(metrics, 'ddim_center_bias_m3s'):.3e} "
            f"ddim_amplitude_raw/contrib/trigger="
            f"{metric_float(metrics, 'ddim_amplitude_loss_raw'):.3e}/"
            f"{metric_float(metrics, 'ddim_amplitude_contrib'):.3e}/"
            f"{metric_float(metrics, 'ddim_amplitude_trigger_rate'):.3f} "
            f"vden={metric_float(metrics, 'loss_v_denoise'):.3e} "
            f"vx0_mae={metric_float(metrics, 'loss_v_x0_phys_diag'):.3e} "
            f"v_mae pred/direct={metric_float(metrics, 'pred_v_mae'):.3e}/"
            f"{metric_float(metrics, 'direct_v_mae'):.3e} "
            f"flow_mae pred/direct={metric_float(metrics, 'pred_flow_mae'):.3e}/"
            f"{metric_float(metrics, 'direct_flow_mae'):.3e} "
            f"resid_z mean/std={metric_float(metrics, 'v32_v_residual_z_mean'):.3f}/"
            f"{metric_float(metrics, 'v32_v_residual_z_std'):.3f} "
            f"energy_loss/trigger="
            f"{metric_float(metrics, 'loss_energy'):.3e}/"
            f"{metric_float(metrics, 'energy_trigger_rate'):.3f} "
            f"t={metric_float(metrics, 't_mean'):.0f}"
        )
    return (
        f"{prefix} "
        f"loss={metric_float(metrics, 'loss'):.4e} "
        f"ukt_flow12_smoothl1_sv={metric_float(metrics, 'old_ukt_flow_loss'):.4e} "
        f"ukt_flow_mae_m3s={metric_float(metrics, 'old_ukt_flow_mae'):.4e} "
        f"ukt_flow_bias_m3s={metric_float(metrics, 'old_ukt_flow_bias'):.4e} "
        f"ukt_v23_mse_diag={metric_float(metrics, 'old_ukt_mse'):.4e} "
        f"diff_mse={metric_float(metrics, 'diffusion_loss'):.4e} "
        f"corr_V/Flow_raw="
        f"{metric_float(metrics, 'loss_corrector'):.3e}/"
        f"{metric_float(metrics, 'loss_corrector_flow'):.3e} "
        f"corr_V/Flow_weighted="
        f"{metric_float(metrics, 'contrib_corrector_v'):.3e}/"
        f"{metric_float(metrics, 'contrib_corrector_flow'):.3e} "
        f"corr_total_weighted="
        f"{metric_float(metrics, 'contrib_corrector'):.3e} "
        f"corr_delta="
        f"{metric_float(metrics, 'corrector_delta_abs'):.3e} "
        f"corr_Flow_mae_before/after="
        f"{metric_float(metrics, 'corrector_flow_mae_before'):.3e}/"
        f"{metric_float(metrics, 'corrector_flow_mae_after'):.3e} "
        f"vden_raw/p2="
        f"{metric_float(metrics, 'loss_v_denoise_uniform_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_v_denoise'):.3e} "
        f"vstruct_raw/w="
        f"{metric_float(metrics, 'loss_v_structure_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_v_structure'):.3e} "
        f"vstruct_scales full/2x/4x="
        f"{metric_float(metrics, 'loss_v_structure_scale_full'):.3e}/"
        f"{metric_float(metrics, 'loss_v_structure_scale_2x'):.3e}/"
        f"{metric_float(metrics, 'loss_v_structure_scale_4x'):.3e} "
        f"vstruct_tw mean/min/max="
        f"{metric_float(metrics, 'structure_reliability_weight_mean'):.2f}/"
        f"{metric_float(metrics, 'structure_reliability_weight_min'):.2f}/"
        f"{metric_float(metrics, 'structure_reliability_weight_max'):.2f} "
        f"vstruct_share="
        f"{metric_float(metrics, 'v_structure_contrib_share'):.2f} "
        f"flow_total/partial/raw/w="
        f"{metric_float(metrics, 'loss_flow_total_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_flow_partial_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_flow_raw'):.3e}/"
        f"{metric_float(metrics, 'loss_flow'):.3e} "
        f"flow_share="
        f"{metric_float(metrics, 'flow_contrib_share'):.2f} "
        f"flow_tw/ew="
        f"{metric_float(metrics, 'flow_reliability_weight_mean'):.2f}/"
        f"{metric_float(metrics, 'flow_epoch_weight'):.2f} "
        f"transport_norm_mae="
        f"{metric_float(metrics, 'transport_component_norm_mae'):.3e} "
        f"diag_vx0="
        f"{metric_float(metrics, 'loss_v_x0_phys_diag'):.3e} "
        f"section_diag="
        f"{metric_float(metrics, 'loss_ukt_section_v_diag'):.3e} "
        f"x0_norm_diag="
        f"{metric_float(metrics, 'loss_x0_norm'):.3e} "
        f"v_mae pred/direct/imp="
        f"{metric_float(metrics, 'pred_v_mae'):.3e}/"
        f"{metric_float(metrics, 'direct_v_mae'):.3e}/"
        f"{metric_float(metrics, 'v_improve'):.3e} "
        f"sec_mae pred/direct/imp="
        f"{metric_float(metrics, 'pred_section_mae'):.3e}/"
        f"{metric_float(metrics, 'direct_section_mae'):.3e}/"
        f"{metric_float(metrics, 'section_improve'):.3e} "
        f"flow_mae pred/direct/imp="
        f"{metric_float(metrics, 'pred_flow_mae'):.3e}/"
        f"{metric_float(metrics, 'direct_flow_mae'):.3e}/"
        f"{metric_float(metrics, 'flow_improve'):.3e} "
        f"res_ratio norm/raw="
        f"{metric_float(metrics, 'residual_norm_abs_ratio'):.2f}/"
        f"{metric_float(metrics, 'residual_raw_abs_ratio'):.2f} "
        f"p2w mean/min/max="
        f"{metric_float(metrics, 'p2_weight_mean'):.3f}/"
        f"{metric_float(metrics, 'p2_weight_min'):.3f}/"
        f"{metric_float(metrics, 'p2_weight_max'):.3f} "
        f"trmse="
        f"{metric_float(metrics, 'target_rmse'):.3e} "
        f"x0_rel="
        f"{metric_float(metrics, 'x0_rel'):.3e} "
        f"eps_rmse="
        f"{metric_float(metrics, 'eps_rmse'):.3e} "
        f"ocean|out/tgt/x0/xt/noise="
        f"{metric_float(metrics, 'out_abs_ocean'):.2e}/"
        f"{metric_float(metrics, 'target_abs_ocean'):.2e}/"
        f"{metric_float(metrics, 'x0_abs_ocean'):.2e}/"
        f"{metric_float(metrics, 'xt_abs_ocean'):.2e}/"
        f"{metric_float(metrics, 'noise_abs_ocean'):.2e} "
        f"land|out/tgt/x0/xt/noise="
        f"{metric_float(metrics, 'out_abs_land'):.2e}/"
        f"{metric_float(metrics, 'target_abs_land'):.2e}/"
        f"{metric_float(metrics, 'x0_abs_land'):.2e}/"
        f"{metric_float(metrics, 'xt_abs_land'):.2e}/"
        f"{metric_float(metrics, 'noise_abs_land'):.2e} "
        f"finite="
        f"{metric_float(metrics, 'finite_out'):.3f}/"
        f"{metric_float(metrics, 'finite_target'):.3f}/"
        f"{metric_float(metrics, 'finite_x0'):.3f}/"
        f"{metric_float(metrics, 'finite_xt'):.3f} "
        f"t={int(metric_float(metrics, 't_min'))}/"
        f"{metric_float(metrics, 't_mean'):.0f}/"
        f"{int(metric_float(metrics, 't_max'))}"
    )

def format_audit_metrics(metrics):
    if metrics is None:
        return "audit=skipped"

    if metrics.get(
        "audit_mode",
        "",
    ) in {
        "trainfast_npz",
        "combined_memmap",
    }:
        return (
            "audit_memmap "
            f"raw_from_norm_abs_ocean/land="
            f"{metric_float(metrics, 'residual_raw_abs_ocean'):.2e}/"
            f"{metric_float(metrics, 'residual_raw_abs_land'):.2e} "
            f"norm_abs_ocean/land="
            f"{metric_float(metrics, 'residual_norm_abs_ocean'):.2e}/"
            f"{metric_float(metrics, 'residual_norm_abs_land'):.2e} "
            f"raw_from_norm_range="
            f"{metric_float(metrics, 'residual_raw_min'):.2e}:"
            f"{metric_float(metrics, 'residual_raw_max'):.2e} "
            f"ybase_norm_range="
            f"{metric_float(metrics, 'ybase_norm_min'):.2e}:"
            f"{metric_float(metrics, 'ybase_norm_max'):.2e} "
            f"finite="
            f"{metric_float(metrics, 'finite_ybase'):.3f}/"
            f"{metric_float(metrics, 'finite_residual_norm'):.3f}/"
            f"{metric_float(metrics, 'finite_residual_raw_from_norm'):.3f}"
        )

    return (
        "audit "
        f"norm->raw_mae_all/ocean={metric_float(metrics, 'norm_raw_mae_all'):.3e}/"
        f"{metric_float(metrics, 'norm_raw_mae_ocean'):.3e} "
        f"field_raw_mae_all/ocean={metric_float(metrics, 'fields_raw_mae_all'):.3e}/"
        f"{metric_float(metrics, 'fields_raw_mae_ocean'):.3e} "
        f"raw->norm_mae_all/ocean={metric_float(metrics, 'raw_norm_mae_all'):.3e}/"
        f"{metric_float(metrics, 'raw_norm_mae_ocean'):.3e}"
    )
# =============================================================================
# 7. Fixed multi-sample DDIM sampling validation
# =============================================================================



def build_fixed_selftest_sample_ids(
    source_sample_ids,
    requested_count,
):
    """
    在指定数据集的完整时间段内等间隔选取固定样本。
    """
    sample_ids = [
        int(sample_id)
        for sample_id in source_sample_ids
    ]

    if len(sample_ids) <= 0:
        raise ValueError(
            "source_sample_ids must be non-empty."
        )

    requested_count = min(
        max(int(requested_count), 1),
        len(sample_ids),
    )

    positions = torch.linspace(
        0,
        len(sample_ids) - 1,
        steps=requested_count,
        dtype=torch.float64,
    ).round().long().tolist()

    selected = []
    selected_set = set()

    for position in positions:
        sample_id = sample_ids[
            int(position)
        ]

        if sample_id not in selected_set:
            selected.append(sample_id)
            selected_set.add(sample_id)

    if len(selected) < requested_count:
        for sample_id in sample_ids:
            if sample_id in selected_set:
                continue

            selected.append(sample_id)
            selected_set.add(sample_id)

            if len(selected) >= requested_count:
                break

    return selected


def _selftest_safe_corr_1d(
    x,
    y,
):
    """
    selftest使用的稳定一维Pearson correlation。

    与正式validation的center correlation定义保持同类：
        corr(prediction, truth)

    不做任何clip、rescale或后处理。
    """
    x = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    y = np.asarray(
        y,
        dtype=np.float64,
    ).reshape(-1)

    if x.size != y.size:
        raise ValueError(
            "selftest corr size mismatch: "
            f"x={x.size}, y={y.size}"
        )

    if x.size <= 1:
        return float("nan")

    x_centered = (
        x - float(np.mean(x))
    )

    y_centered = (
        y - float(np.mean(y))
    )

    denominator = float(
        np.sqrt(
            np.sum(
                x_centered ** 2
            )
            * np.sum(
                y_centered ** 2
            )
        )
    )

    if (
        not np.isfinite(denominator)
        or denominator <= 1e-12
    ):
        return float("nan")

    value = float(
        np.sum(
            x_centered
            * y_centered
        )
        / denominator
    )

    if not np.isfinite(value):
        return float("nan")

    return value


def _selftest_safe_ols_slope(
    x,
    y,
):
    """
    计算：
        y = intercept + slope * x

    这里只返回slope，用于conditional-center amplitude诊断。
    """
    x = np.asarray(
        x,
        dtype=np.float64,
    ).reshape(-1)

    y = np.asarray(
        y,
        dtype=np.float64,
    ).reshape(-1)

    if x.size != y.size:
        raise ValueError(
            "selftest slope size mismatch: "
            f"x={x.size}, y={y.size}"
        )

    if x.size <= 1:
        return float("nan")

    x_mean = float(
        np.mean(x)
    )

    y_mean = float(
        np.mean(y)
    )

    x_centered = (
        x - x_mean
    )

    y_centered = (
        y - y_mean
    )

    denominator = float(
        np.sum(
            x_centered ** 2
        )
    )

    if (
        not np.isfinite(denominator)
        or denominator <= 1e-12
    ):
        return float("nan")

    value = float(
        np.sum(
            x_centered
            * y_centered
        )
        / denominator
    )

    if not np.isfinite(value):
        return float("nan")

    return value


def _selftest_nanmean(
    values,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    finite_mask = np.isfinite(
        values
    )

    if not bool(
        finite_mask.any()
    ):
        return float("nan")

    return float(
        np.mean(
            values[finite_mask]
        )
    )


def new_v27_step_diagnostics(
    steps,
    target_device,
):
    """
    为每个DDIM步骤准备一组12 Lead汇总统计量。

    只保存统计量，不保存完整预测场。
    """
    keys = (
        "v_before",
        "v_after",
        "section_before",
        "section_after",
        "flow_before",
        "flow_after",
        "delta_abs",
        "delta_sq",
        "pred_abs",
        "direction_cos",
        "gate_sum",
    )

    return [
        {
            **{
                key: torch.zeros(
                    12,
                    device=target_device,
                    dtype=torch.float64,
                )
                for key in keys
            },
            "gate_min": torch.full(
                (12,),
                float("inf"),
                device=target_device,
                dtype=torch.float64,
            ),
            "gate_max": torch.full(
                (12,),
                -float("inf"),
                device=target_device,
                dtype=torch.float64,
            ),
            "count": 0,
            "t": None,
            "nonfinite": 0,
        }
        for _ in range(steps)
    ]


def update_v27_step_diagnostics(
    stats,
    step_idx,
    t,
    before,
    after,
    gate,
    truth_norm,
    v_base_phys,
    v_true_phys,
    flow_truth,
    residual_stats,
    h_diff_tensor,
    output_mask,
):
    """
    同一DDIM状态下，比较Corrector修正前后的误差。

    before/after:
        [B,12,39,H,W]
        标准化V残差。

    输出仅累积每个Lead的标量，不保存完整场。
    """
    cur = stats[int(step_idx)]

    mask = mask5_from_output_mask(
        output_mask,
        before,
    )

    b = int(before.size(0))

    if cur["t"] is None:
        cur["t"] = int(t[0].item())

    if not bool(
        torch.isfinite(before).all()
        & torch.isfinite(after).all()
    ):
        cur["nonfinite"] += 1
        return

    b_phys = (
        v_base_phys
        + denormalize_residual_norm(
            before,
            residual_stats,
        ) * mask
    )

    a_phys = (
        v_base_phys
        + denormalize_residual_norm(
            after,
            residual_stats,
        ) * mask
    )

    err_b = (
        (b_phys - v_true_phys).abs()
        * mask
    )

    err_a = (
        (a_phys - v_true_phys).abs()
        * mask
    )

    denom = mask.sum().clamp_min(1.0)

    cur["v_before"] += (
        err_b.sum(dim=(0, 2, 3, 4))
        / denom
    ).double()

    cur["v_after"] += (
        err_a.sum(dim=(0, 2, 3, 4))
        / denom
    ).double()

    # 使用UKT断面直接积分涉及的空间区域，
    # 这里只计算V场MAE，不额外定义训练Loss。
    section_mask = torch.zeros_like(mask)

    section_mask[
        :, :, :29, 37:39, 21:26
    ] = mask[
        :, :, :29, 37:39, 21:26
    ]

    section_denom = (
        section_mask.sum()
        .clamp_min(1.0)
    )

    cur["section_before"] += (
        (err_b * section_mask)
        .sum(dim=(0, 2, 3, 4))
        .double()
        / section_denom
    )

    cur["section_after"] += (
        (err_a * section_mask)
        .sum(dim=(0, 2, 3, 4))
        .double()
        / section_denom
    )

    flow_before = compute_ukt_from_v_phys(
        b_phys,
        h_diff_tensor,
    )

    flow_after = compute_ukt_from_v_phys(
        a_phys,
        h_diff_tensor,
    )

    cur["flow_before"] += (
        (flow_before - flow_truth)
        .abs()
        .sum(dim=0)
        .double()
    )

    cur["flow_after"] += (
        (flow_after - flow_truth)
        .abs()
        .sum(dim=0)
        .double()
    )

    applied = (after - before) * mask

    desired = (
        (truth_norm - before)
        * mask
    )

    cur["delta_abs"] += (
        applied.abs()
        .sum(dim=(0, 2, 3, 4))
        .double()
        / denom
    )

    cur["delta_sq"] += (
        applied.square()
        .sum(dim=(0, 2, 3, 4))
        .double()
        / denom
    )

    cur["pred_abs"] += (
        (before.abs() * mask)
        .sum(dim=(0, 2, 3, 4))
        .double()
        / denom
    )

    # 对每个样本、每个Lead，检查修正方向
    # 是否与该步真实预测误差一致。
    dot = (
        (applied * desired)
        .sum(dim=(2, 3, 4))
    )

    anorm = (
        applied.square()
        .sum(dim=(2, 3, 4))
        .sqrt()
    )

    dnorm = (
        desired.square()
        .sum(dim=(2, 3, 4))
        .sqrt()
    )

    cos = torch.where(
        anorm > 1e-10,
        dot / (
            anorm * dnorm
        ).clamp_min(1e-10),
        torch.zeros_like(dot),
    )

    cur["direction_cos"] += (
        cos.sum(dim=0).double()
    )

    if gate is not None:
        gate_lead = (
            gate.reshape(b, 12)
            .double()
        )

        cur["gate_sum"] += (
            gate_lead.sum(dim=0)
        )

        cur["gate_min"] = torch.minimum(
            cur["gate_min"],
            gate_lead.min(dim=0).values,
        )

        cur["gate_max"] = torch.maximum(
            cur["gate_max"],
            gate_lead.max(dim=0).values,
        )

    cur["count"] += b


def print_v27_step_diagnostics(
    stats,
    epoch,
):
    """
    Selftest结束后统一打印逐DDIM步骤结果。

    所有误差均为集合成员层面的配对诊断，
    不等同于最终集合平均预报误差。
    """
    for step_idx, cur in enumerate(stats):
        n = max(int(cur["count"]), 1)

        b = (
            cur["v_before"] / n
        ).mean().item()

        a = (
            cur["v_after"] / n
        ).mean().item()

        sb = (
            cur["section_before"] / n
        ).mean().item()

        sa = (
            cur["section_after"] / n
        ).mean().item()

        fb = (
            cur["flow_before"] / n
        ).mean().item()

        fa = (
            cur["flow_after"] / n
        ).mean().item()

        delta_rms = (
            (cur["delta_sq"] / n)
            .mean()
            .sqrt()
            .item()
        )

        delta_ratio = (
            cur["delta_abs"].sum()
            / cur["pred_abs"].sum().clamp_min(1e-10)
        ).item()

        direction_cos = (
            cur["direction_cos"] / n
        ).mean().item()

        gate_mean = (
            cur["gate_sum"] / n
        ).mean().item()

        gate_min = (
            cur["gate_min"].min().item()
        )

        gate_max = (
            cur["gate_max"].max().item()
        )

        print(
            "[selftest_corrector_step] "
            f"epoch={epoch} "
            f"step={step_idx + 1}/{len(stats)} "
            f"t={cur['t']} "
            f"member_samples={cur['count']} "
            f"V_MAE_before={b:.6e} "
            f"V_MAE_after={a:.6e} "
            f"V_MAE_improve={b-a:.6e} "
            f"UKT_V_MAE_before={sb:.6e} "
            f"UKT_V_MAE_after={sa:.6e} "
            f"Flow_MAE_before={fb:.6e} "
            f"Flow_MAE_after={fa:.6e} "
            f"Flow_MAE_improve={fb-fa:.6e} "
            f"AppliedDelta_RMS={delta_rms:.6e} "
            f"Delta_to_pred_abs={delta_ratio:.6e} "
            f"Direction_cos={direction_cos:.5f} "
            f"Gate_mean={gate_mean:.5f} "
            f"Gate_min={gate_min:.5f} "
            f"Gate_max={gate_max:.5f} "
            f"nonfinite={cur['nonfinite']}",
            flush=True,
        )

    # 汇总每个Lead跨全部DDIM步骤的平均即时修正收益。
    for lead in range(12):
        v_improve = sum(
            (
                (
                    s["v_before"][lead]
                    - s["v_after"][lead]
                )
                / max(s["count"], 1)
            ).item()
            for s in stats
        ) / len(stats)

        flow_improve = sum(
            (
                (
                    s["flow_before"][lead]
                    - s["flow_after"][lead]
                )
                / max(s["count"], 1)
            ).item()
            for s in stats
        ) / len(stats)

        print(
            "[selftest_corrector_lead] "
            f"epoch={epoch} "
            f"lead={lead + 1} "
            f"avg_step_V_MAE_improve={v_improve:.6e} "
            f"avg_step_Flow_MAE_improve={flow_improve:.6e}",
            flush=True,
        )


@torch.no_grad()
def run_epoch_field_diffusion_selftest(
    model,
    old_ukt,
    selftest_loader,
    residual_stats,
    max_min_list,
    h_diff_tensor,
    output_mask,
    epoch,
    initial_direct_cache=None,
    ddim_amplitude_thresholds_m3s=None,
):
    """
    训练期间的小规模ensemble sanity check。

    V21增强版重点保留/新增：
        1. V ensemble-mean MAE / direct V MAE；
        2. Flow ensemble-mean MAE / direct Flow MAE / ratio / delta；
        3. Flow ensemble-mean corr / direct corr / delta corr；
        4. lead-wise ensemble/direct/delta correlation；
        5. conditional-center corr / slope；
        6. Flow fair CRPS；
        7. Flow spread / RMSE / corrected SSR；
        8. lead-wise corrected SSR；
        9. min-max、central-80%、central-90% coverage；
       10. overall rank histogram；
       11. Flow bias。

    注意：
        当前正式validation对UKT Flow使用的是逐lead Pearson corr，
        不是去气候态后的严格ACC；selftest沿用同一定义，
        避免训练warning与正式validation指标定义不一致。

    仍不执行：
        spread-skill bins、difficulty groups、condition shuffle、
        trajectory depth-response / error-growth、sampler sensitivity、
        transport covariance诊断。

    该selftest只用于发现sampling center恶化、采样爆炸、
    坍缩或严重偏移等异常；不参与checkpoint selection，
    也不触发early stop。
    """
    if selftest_loader is None:
        return None

    model_was_training = bool(
        model.training
    )
    model.eval()

    total_flow_value_count = 0.0
    v_value_count = 0.0

    ens_v_abs_sum = 0.0
    direct_v_abs_sum = 0.0

    flow_mean_abs_error_sum = 0.0
    flow_direct_abs_error_sum = 0.0
    flow_fair_crps_sum = 0.0
    flow_mean_sq_error_sum = 0.0
    flow_variance_sum = 0.0
    flow_bias_sum = 0.0

    all_sample_ids = []

    # 仅保存[B,12]的UKT序列用于center diagnostics，
    # 不保存完整物理场，不会引入显著显存/内存开销。
    flow_true_chunks = []
    flow_base_chunks = []
    flow_mean_chunks = []
    flow_member_chunks = []

    step_diag = (
        new_v27_step_diagnostics(
            selftest_sample_steps,
            device,
        )
        if (
            model.corrector_enabled
            and selftest_corrector_diagnostics
            and selftest_sampler == "ddim"
        )
        else None
    )

    for batch_idx, (
        x_hist,
        y_true,
        sample_id,
        dataset_profile,
    ) in enumerate(selftest_loader):
        del dataset_profile

        x_hist = x_hist.to(
            device,
            non_blocking=True,
        ).float()

        y_true = y_true.to(
            device,
            non_blocking=True,
        ).float()

        y_base, _ = run_frozen_old_ukt_conditions(
            old_ukt=old_ukt,
            x_hist=x_hist,
        )

        online_fields = build_online_residual_target(
            y_true=y_true,
            y_base=y_base,
            max_min_list=max_min_list,
            residual_stats=residual_stats,
        )

        condition_mask5 = mask5_from_output_mask(
            output_mask,
            y_base,
        )

        if mask_condition:
            y_base_model = (
                y_base * condition_mask5
            )
        else:
            y_base_model = y_base

        x_hist_model = (
            x_hist * mask5_from_output_mask(
                output_mask,
                x_hist,
            )
            if mask_condition
            else x_hist
        )



        if device.type == "cuda":
            fork_devices = [
                int(device.index)
            ]
        else:
            fork_devices = []

        batch_seed = (
            int(selftest_noise_seed)
            + int(batch_idx) * 1_000_003
        )

        step_callback = None

        if step_diag is not None:
            diag_mask = mask5_from_output_mask(
                output_mask,
                online_fields["v_base_phys"],
            )

            diag_base_phys = (
                online_fields["v_base_phys"]
                * diag_mask
            )

            diag_true_phys = (
                online_fields["v_true_phys"]
                * diag_mask
            )

            diag_truth_norm = (
                online_fields["residual_norm"]
            )

            # 真值UKT Flow只与当前Batch有关，
            # 不随集合成员和DDIM步骤改变。
            diag_flow_truth = compute_ukt_from_v_phys(
                diag_true_phys,
                h_diff_tensor,
            )

            def step_callback(
                member_idx,
                step_idx,
                t,
                before,
                after,
                gate,
            ):
                update_v27_step_diagnostics(
                    step_diag,
                    step_idx,
                    t,
                    before,
                    after,
                    gate,
                    diag_truth_norm,
                    diag_base_phys,
                    diag_true_phys,
                    diag_flow_truth,
                    residual_stats,
                    h_diff_tensor,
                    output_mask,
                )

        with torch.random.fork_rng(
            devices=fork_devices,
            enabled=True,
        ):
            torch.manual_seed(
                batch_seed
            )

            if device.type == "cuda":
                torch.cuda.manual_seed(
                    batch_seed
                )

            residual_norm_samples = model.sample_members(
                y_base=y_base_model,
                x_hist=x_hist_model,
                num_members=selftest_num_members,
                sample_steps=selftest_sample_steps,
                sampler=selftest_sampler,
                eta=selftest_eta,
                prediction_type=prediction_type,
                return_member_first=True,
                sample_mask=output_mask,
                step_callback=step_callback,
            )

        if mask_generated_residual:
            residual_norm_samples = apply_output_mask(
                residual_norm_samples,
                output_mask,
            )

        residual_raw_samples = denormalize_residual_norm(
            residual_norm=residual_norm_samples,
            residual_stats=residual_stats,
        )

        if mask_generated_residual:
            residual_raw_samples = apply_output_mask(
                residual_raw_samples,
                output_mask,
            )

        v_base_phys = (
            online_fields[
                "v_base_phys"
            ]
            .contiguous()
        )

        v_true_phys = (
            online_fields[
                "v_true_phys"
            ]
            .contiguous()
        )

        v_mask5 = mask5_from_output_mask(
            output_mask,
            v_base_phys,
        )

        v_base_phys = (
            v_base_phys * v_mask5
        )

        v_true_phys = (
            v_true_phys * v_mask5
        )

        v_member_phys = (
            v_base_phys.unsqueeze(0)
            + residual_raw_samples
        )

        v_ens_mean_phys = (
            v_member_phys.mean(dim=0)
        )

        member_num = int(
            v_member_phys.size(0)
        )
        batch_num = int(
            v_member_phys.size(1)
        )
        lead_num = int(
            v_member_phys.size(2)
        )

        expanded_v_mask = v_mask5.expand_as(
            v_ens_mean_phys
        )

        cur_v_count = float(
            expanded_v_mask.sum().item()
        )

        ens_v_abs_sum += float(
            (
                (
                    v_ens_mean_phys
                    - v_true_phys
                ).abs()
                * expanded_v_mask
            ).sum().item()
        )

        direct_v_abs_sum += float(
            (
                (
                    v_base_phys
                    - v_true_phys
                ).abs()
                * expanded_v_mask
            ).sum().item()
        )

        v_value_count += cur_v_count

        flow_pred = (
            compute_ukt_from_v_phys(
                v_member_phys.reshape(
                    member_num * batch_num,
                    lead_num,
                    39,
                    61,
                    105,
                ),
                h_diff_tensor=h_diff_tensor,
            )
            .view(
                member_num,
                batch_num,
                lead_num,
            )
        )

        flow_true = compute_ukt_from_v_phys(
            v_true_phys,
            h_diff_tensor,
        )

        flow_base = compute_ukt_from_v_phys(
            v_base_phys,
            h_diff_tensor,
        )

        flow_mean = flow_pred.mean(
            dim=0
        )

        flow_mean_error = (
            flow_mean - flow_true
        )

        flow_direct_error = (
            flow_base - flow_true
        )

        flow_member_abs_error = (
            flow_pred
            - flow_true.unsqueeze(0)
        ).abs().mean(dim=0)

        flow_variance = flow_pred.var(
            dim=0,
            unbiased=True,
        )

        pairwise_member_abs = (
            flow_pred.unsqueeze(1)
            - flow_pred.unsqueeze(0)
        ).abs().mean(dim=(0, 1))

        fair_pairwise_member_abs = (
            pairwise_member_abs
            * float(member_num)
            / float(member_num - 1)
        )

        flow_fair_crps = (
            flow_member_abs_error
            - 0.5
            * fair_pairwise_member_abs
        )

        cur_flow_value_count = float(
            batch_num * lead_num
        )

        flow_mean_abs_error_sum += float(
            flow_mean_error
            .abs()
            .sum()
            .item()
        )

        flow_direct_abs_error_sum += float(
            flow_direct_error
            .abs()
            .sum()
            .item()
        )

        flow_fair_crps_sum += float(
            flow_fair_crps
            .sum()
            .item()
        )

        flow_mean_sq_error_sum += float(
            (
                flow_mean_error ** 2
            ).sum().item()
        )

        flow_variance_sum += float(
            flow_variance
            .sum()
            .item()
        )

        flow_bias_sum += float(
            flow_mean_error
            .sum()
            .item()
        )

        total_flow_value_count += (
            cur_flow_value_count
        )

        flow_true_chunks.append(
            flow_true.detach()
            .float()
            .cpu()
        )

        flow_base_chunks.append(
            flow_base.detach()
            .float()
            .cpu()
        )

        flow_mean_chunks.append(
            flow_mean.detach()
            .float()
            .cpu()
        )

        # [M,B,T] -> [B,M,T]，用于selftest的
        # lead-wise SSR、coverage和rank histogram。
        # 这里只保存UKT标量序列，不保存完整物理场。
        flow_member_chunks.append(
            flow_pred.detach()
            .float()
            .cpu()
            .permute(1, 0, 2)
            .contiguous()
        )

        if torch.is_tensor(sample_id):
            batch_sample_ids = (
                sample_id.detach()
                .cpu()
                .view(-1)
                .tolist()
            )
        else:
            batch_sample_ids = list(
                sample_id
            )

        all_sample_ids.extend(
            int(value)
            for value in batch_sample_ids
        )

        if is_main_process():
            batch_flow_mae = float(
                flow_mean_error
                .abs()
                .mean()
                .item()
            )

            batch_direct_flow_mae = float(
                flow_direct_error
                .abs()
                .mean()
                .item()
            )

            print(
                "[selftest_batch] "
                f"epoch={epoch} "
                f"batch={batch_idx} "
                f"sample_id="
                f"{sample_id_to_string(sample_id, max_items=8)} "
                f"B={batch_num} "
                f"M={member_num} "
                f"flow_ens/direct/ratio="
                f"{batch_flow_mae:.6e}/"
                f"{batch_direct_flow_mae:.6e}/"
                f"{batch_flow_mae / max(batch_direct_flow_mae, 1e-12):.4f} "
                f"fair_crps="
                f"{float(flow_fair_crps.mean().item()):.6e}",
                flush=True,
            )

            if (
                print_selftest_flow_series
                and batch_idx == 0
            ):
                print(
                    "[selftest_flow_series] "
                    f"epoch={epoch} "
                    f"sample_id={int(batch_sample_ids[0])} "
                    f"true={series_to_string(flow_true[0])} "
                    f"base={series_to_string(flow_base[0])} "
                    f"ens_mean={series_to_string(flow_mean[0])} "
                    f"ens_std="
                    f"{series_to_string(torch.sqrt(flow_variance[0]))}",
                    flush=True,
                )

    if total_flow_value_count <= 0.0:
        if model_was_training:
            model.train()

        if is_main_process():
            print(
                "[selftest] empty loader, skipped.",
                flush=True,
            )

        return None

    v_count_safe = max(
        v_value_count,
        1.0,
    )

    flow_count_safe = max(
        total_flow_value_count,
        1.0,
    )

    sampling_v_mae = (
        ens_v_abs_sum
        / v_count_safe
    )

    sampling_direct_v_mae = (
        direct_v_abs_sum
        / v_count_safe
    )

    sampling_flow_mae = (
        flow_mean_abs_error_sum
        / flow_count_safe
    )

    sampling_direct_flow_mae = (
        flow_direct_abs_error_sum
        / flow_count_safe
    )

    sampling_flow_ratio = (
        sampling_flow_mae
        / max(
            sampling_direct_flow_mae,
            1e-12,
        )
    )

    sampling_flow_fair_crps = (
        flow_fair_crps_sum
        / flow_count_safe
    )

    sampling_flow_rmse = (
        flow_mean_sq_error_sum
        / flow_count_safe
    ) ** 0.5

    sampling_flow_spread = (
        flow_variance_sum
        / flow_count_safe
    ) ** 0.5

    sampling_flow_ssr_uncorrected = (
        sampling_flow_spread
        / max(
            sampling_flow_rmse,
            1e-12,
        )
    )

    sampling_flow_ssr_correction = (
        (
            float(
                selftest_num_members + 1
            )
            / float(
                selftest_num_members
            )
        ) ** 0.5
    )

    sampling_flow_ssr = (
        sampling_flow_ssr_uncorrected
        * sampling_flow_ssr_correction
    )

    sampling_flow_bias = (
        flow_bias_sum
        / flow_count_safe
    )

    sampling_flow_mae_improve = (
        sampling_direct_flow_mae
        - sampling_flow_mae
    )

    if (
        len(flow_true_chunks) <= 0
        or len(flow_base_chunks) <= 0
        or len(flow_mean_chunks) <= 0
        or len(flow_member_chunks) <= 0
    ):
        raise RuntimeError(
            "selftest center diagnostics received "
            "no UKT flow chunks."
        )

    flow_true_all = (
        torch.cat(
            flow_true_chunks,
            dim=0,
        )
        .numpy()
        .astype(
            np.float64,
            copy=False,
        )
    )

    flow_base_all = (
        torch.cat(
            flow_base_chunks,
            dim=0,
        )
        .numpy()
        .astype(
            np.float64,
            copy=False,
        )
    )

    flow_mean_all = (
        torch.cat(
            flow_mean_chunks,
            dim=0,
        )
        .numpy()
        .astype(
            np.float64,
            copy=False,
        )
    )

    flow_members_all = (
        torch.cat(
            flow_member_chunks,
            dim=0,
        )
        .numpy()
        .astype(
            np.float64,
            copy=False,
        )
    )

    if (
        flow_true_all.shape
        != flow_base_all.shape
        or flow_true_all.shape
        != flow_mean_all.shape
    ):
        raise RuntimeError(
            "selftest flow center shape mismatch: "
            f"true={flow_true_all.shape}, "
            f"base={flow_base_all.shape}, "
            f"mean={flow_mean_all.shape}"
        )

    if (
        flow_true_all.ndim != 2
        or int(flow_true_all.shape[1])
        != int(output_len)
    ):
        raise RuntimeError(
            "selftest flow arrays should be [N,12], "
            f"got {flow_true_all.shape}"
        )

    expected_member_shape = (
        int(flow_true_all.shape[0]),
        int(selftest_num_members),
        int(output_len),
    )

    if tuple(flow_members_all.shape) != expected_member_shape:
        raise RuntimeError(
            "selftest flow member array should be [N,M,12], "
            f"expected={expected_member_shape}, "
            f"got={flow_members_all.shape}"
        )

    direct_initial_comparison = None
    if initial_direct_cache is not None:
        direct_initial_comparison = _selftest_initial_direct_comparison(
            all_sample_ids, flow_true_all, flow_base_all,
            initial_direct_cache, epoch,
        )

    direct_flow_corr_lead = []
    ensemble_flow_corr_lead = []
    delta_flow_corr_lead = []

    conditional_corr_lead = []
    conditional_slope_lead = []

    for lead_index in range(
        int(output_len)
    ):
        true_cur = flow_true_all[
            :,
            lead_index,
        ]

        direct_cur = flow_base_all[
            :,
            lead_index,
        ]

        ensemble_cur = flow_mean_all[
            :,
            lead_index,
        ]

        direct_corr = (
            _selftest_safe_corr_1d(
                direct_cur,
                true_cur,
            )
        )

        ensemble_corr = (
            _selftest_safe_corr_1d(
                ensemble_cur,
                true_cur,
            )
        )

        if (
            np.isfinite(direct_corr)
            and np.isfinite(ensemble_corr)
        ):
            delta_corr = float(
                ensemble_corr
                - direct_corr
            )
        else:
            delta_corr = float(
                "nan"
            )

        delta_q_true = (
            true_cur
            - direct_cur
        )

        delta_q_gen = (
            ensemble_cur
            - direct_cur
        )

        conditional_corr = (
            _selftest_safe_corr_1d(
                delta_q_true,
                delta_q_gen,
            )
        )

        conditional_slope = (
            _selftest_safe_ols_slope(
                delta_q_true,
                delta_q_gen,
            )
        )

        direct_flow_corr_lead.append(
            float(direct_corr)
        )

        ensemble_flow_corr_lead.append(
            float(ensemble_corr)
        )

        delta_flow_corr_lead.append(
            float(delta_corr)
        )

        conditional_corr_lead.append(
            float(conditional_corr)
        )

        conditional_slope_lead.append(
            float(conditional_slope)
        )

    sampling_direct_flow_corr = (
        _selftest_nanmean(
            direct_flow_corr_lead
        )
    )

    sampling_flow_corr = (
        _selftest_nanmean(
            ensemble_flow_corr_lead
        )
    )

    sampling_delta_flow_corr = (
        _selftest_nanmean(
            delta_flow_corr_lead
        )
    )

    sampling_conditional_corr = (
        _selftest_nanmean(
            conditional_corr_lead
        )
    )

    sampling_conditional_slope = (
        _selftest_nanmean(
            conditional_slope_lead
        )
    )

    # 普通有限集合CRPS：避免仅依赖具有独立性假设的Fair CRPS。
    crps_observation_term = np.abs(
        flow_members_all - flow_true_all[:, None, :]
    ).mean(axis=1)
    crps_pair_term = 0.5 * np.abs(
        flow_members_all[:, :, None, :] - flow_members_all[:, None, :, :]
    ).mean(axis=(1, 2))
    sampling_flow_crps = float(
        (crps_observation_term - crps_pair_term).mean()
    )

    # 未Recenter的原生DDIM中心偏移：相对本epoch微调Direct。
    native_delta = flow_mean_all - flow_base_all
    native_delta_bias = float(native_delta.mean())
    native_delta_abs = float(np.abs(native_delta).mean())
    native_delta_lead = native_delta.mean(axis=0)
    native_delta_abs_lead = np.abs(native_delta).mean(axis=0)
    native_center_negative_rate = float((native_delta < 0.0).mean())
    native_center_positive_rate = float((native_delta > 0.0).mean())
    native_center_negative_abs_m3s = float(np.maximum(-native_delta, 0.0).mean())
    native_center_negative_rate_lead = (native_delta < 0.0).mean(axis=0)
    native_center_positive_rate_lead = (native_delta > 0.0).mean(axis=0)
    native_center_negative_abs_lead_m3s = np.maximum(-native_delta, 0.0).mean(axis=0)

    # V35: 原生完整DDIM结果的二次诊断，不增加任何采样。
    direct_error_abs = np.abs(flow_base_all - flow_true_all)
    center_error_abs = np.abs(flow_mean_all - flow_true_all)

    direct_mae_all = float(direct_error_abs.mean())
    center_mae_all = float(center_error_abs.mean())
    direct_mae_lead = direct_error_abs.mean(axis=0)
    center_mae_lead = center_error_abs.mean(axis=0)

    center_shift_abs_all = np.abs(native_delta)

    native_shift_to_direct_mae = native_delta_abs / max(direct_mae_all, 1e-12)
    native_shift_to_direct_mae_lead = (
        native_delta_abs_lead / np.maximum(direct_mae_lead, 1e-12)
    )

    center_mae_change_pct = (
        100.0 * (center_mae_all - direct_mae_all) / max(direct_mae_all, 1e-12)
    )

    center_mae_change_pct_lead = (
        100.0 * (center_mae_lead - direct_mae_lead)
        / np.maximum(direct_mae_lead, 1e-12)
    )

    center_worse_rate = float((center_error_abs > direct_error_abs).mean())

    center_worse_rate_lead = (
        (center_error_abs > direct_error_abs).mean(axis=0)
    )

    shift_p50, shift_p90, shift_p95 = np.quantile(
        center_shift_abs_all, [0.50, 0.90, 0.95]
    )

    shift_p90_lead = np.quantile(center_shift_abs_all, 0.90, axis=0)
    shift_max = float(center_shift_abs_all.max())

    # 每个生成成员相对同Epoch微调Direct的实际订正（未修改原生输出）。
    member_correction_abs = np.abs(
        flow_members_all - flow_base_all[:, None, :]
    )

    true_correction_abs = np.abs(flow_true_all - flow_base_all)

    amplitude_abs_mean = float(member_correction_abs.mean())
    amplitude_abs_p90 = float(np.quantile(member_correction_abs, 0.90))
    amplitude_abs_p95 = float(np.quantile(member_correction_abs, 0.95))
    amplitude_abs_max = float(member_correction_abs.max())

    amplitude_abs_mean_lead = member_correction_abs.mean(axis=(0, 1))
    true_correction_abs_mean = float(true_correction_abs.mean())
    true_correction_abs_mean_lead = true_correction_abs.mean(axis=0)

    amplitude_exceed_rate = float("nan")
    amplitude_exceed_rate_lead = np.full(output_len, np.nan)
    true_correction_exceed_rate = float("nan")
    reference_thresholds = None

    if ddim_amplitude_thresholds_m3s is not None:
        reference_thresholds = np.asarray(
            ddim_amplitude_thresholds_m3s, dtype=np.float64,
        ).reshape(-1)

        if reference_thresholds.shape != (output_len,):
            raise RuntimeError(
                f"V35 amplitude threshold shape invalid: {reference_thresholds.shape}"
            )

        exceed = member_correction_abs > reference_thresholds[None, None, :]

        amplitude_exceed_rate = float(exceed.mean())
        amplitude_exceed_rate_lead = exceed.mean(axis=(0, 1))

        true_correction_exceed_rate = float(
            (true_correction_abs > reference_thresholds[None, :]).mean()
        )

    # =========================================================
    # Enhanced probabilistic selftest diagnostics
    # =========================================================
    # flow_members_all: [N,M,T]
    # flow_true_all:    [N,T]

    member_variance_all = np.var(
        flow_members_all,
        axis=1,
        ddof=1,
    )

    flow_error_all = (
        flow_mean_all
        - flow_true_all
    )

    # ---------------------------------------------------------
    # Lead-wise spread / RMSE / corrected SSR
    # ---------------------------------------------------------
    sampling_flow_spread_lead = np.sqrt(
        np.mean(
            member_variance_all,
            axis=0,
        )
    )

    sampling_flow_rmse_lead = np.sqrt(
        np.mean(
            flow_error_all ** 2,
            axis=0,
        )
    )

    sampling_flow_ssr_lead = (
        sampling_flow_spread_lead
        / np.maximum(
            sampling_flow_rmse_lead,
            1e-12,
        )
        * sampling_flow_ssr_correction
    )

    # ---------------------------------------------------------
    # Ensemble min-max coverage
    # ---------------------------------------------------------
    flow_member_min = np.min(
        flow_members_all,
        axis=1,
    )

    flow_member_max = np.max(
        flow_members_all,
        axis=1,
    )

    minmax_covered = (
        (flow_true_all >= flow_member_min)
        & (flow_true_all <= flow_member_max)
    )

    sampling_flow_minmax_coverage_lead = (
        minmax_covered.mean(axis=0)
    )

    sampling_flow_minmax_coverage = float(
        minmax_covered.mean()
    )

    # 对exchangeable calibrated M-member ensemble，
    # truth位于ensemble min/max内部的理论概率为：
    # (M - 1) / (M + 1)
    sampling_flow_minmax_expected_coverage = (
        float(selftest_num_members - 1)
        / float(selftest_num_members + 1)
    )

    # ---------------------------------------------------------
    # Central 80% coverage
    # ---------------------------------------------------------
    central80_lower = np.quantile(
        flow_members_all,
        0.10,
        axis=1,
    )

    central80_upper = np.quantile(
        flow_members_all,
        0.90,
        axis=1,
    )

    central80_covered = (
        (flow_true_all >= central80_lower)
        & (flow_true_all <= central80_upper)
    )

    sampling_flow_coverage80_lead = (
        central80_covered.mean(axis=0)
    )

    sampling_flow_coverage80 = float(
        central80_covered.mean()
    )

    # ---------------------------------------------------------
    # Central 90% coverage
    # ---------------------------------------------------------
    central90_lower = np.quantile(
        flow_members_all,
        0.05,
        axis=1,
    )

    central90_upper = np.quantile(
        flow_members_all,
        0.95,
        axis=1,
    )

    central90_covered = (
        (flow_true_all >= central90_lower)
        & (flow_true_all <= central90_upper)
    )

    sampling_flow_coverage90_lead = (
        central90_covered.mean(axis=0)
    )

    sampling_flow_coverage90 = float(
        central90_covered.mean()
    )

    # ---------------------------------------------------------
    # Rank histogram
    #
    # rank = ensemble中小于truth的成员数，
    # 因此共有M+1个rank bins。
    # ---------------------------------------------------------
    truth_rank = np.sum(
        flow_members_all
        < flow_true_all[:, None, :],
        axis=1,
    ).astype(np.int64)

    sampling_flow_rank_histogram = (
        np.bincount(
            truth_rank.reshape(-1),
            minlength=(
                int(selftest_num_members)
                + 1
            ),
        )
        .astype(np.int64)
        .tolist()
    )

    sampling_metrics = {
        "epoch": int(epoch),
        "split": str(selftest_split),
        "sample_count": int(
            len(all_sample_ids)
        ),
        "sample_ids": list(
            all_sample_ids
        ),
        "num_members": int(
            selftest_num_members
        ),
        "sample_steps": int(
            selftest_sample_steps
        ),
        "sampler": str(
            selftest_sampler
        ),
        "eta": float(
            selftest_eta
        ),
        "sampling_v_mae": float(
            sampling_v_mae
        ),
        "sampling_direct_v_mae": float(
            sampling_direct_v_mae
        ),
        "sampling_flow_mae": float(
            sampling_flow_mae
        ),
        "sampling_direct_flow_mae": float(
            sampling_direct_flow_mae
        ),
        "sampling_flow_mae_improve": float(
            sampling_flow_mae_improve
        ),
        "sampling_flow_ratio": float(
            sampling_flow_ratio
        ),
        "sampling_direct_flow_corr": float(
            sampling_direct_flow_corr
        ),
        "sampling_flow_corr": float(
            sampling_flow_corr
        ),
        "sampling_delta_flow_corr": float(
            sampling_delta_flow_corr
        ),
        "sampling_direct_flow_corr_lead": list(
            direct_flow_corr_lead
        ),
        "sampling_flow_corr_lead": list(
            ensemble_flow_corr_lead
        ),
        "sampling_delta_flow_corr_lead": list(
            delta_flow_corr_lead
        ),
        "sampling_conditional_corr": float(
            sampling_conditional_corr
        ),
        "sampling_conditional_slope": float(
            sampling_conditional_slope
        ),
        "sampling_conditional_corr_lead": list(
            conditional_corr_lead
        ),
        "sampling_conditional_slope_lead": list(
            conditional_slope_lead
        ),
        "sampling_flow_crps": float(sampling_flow_crps),
        "sampling_flow_fair_crps": float(
            sampling_flow_fair_crps
        ),
        "sampling_flow_rmse": float(
            sampling_flow_rmse
        ),
        "sampling_native_center_shift_bias_m3s": native_delta_bias,
        "sampling_native_center_shift_mae_m3s": native_delta_abs,
        "sampling_native_center_shift_lead_m3s": native_delta_lead.tolist(),
        "sampling_native_center_shift_abs_lead_m3s": native_delta_abs_lead.tolist(),
        "sampling_native_center_negative_rate": native_center_negative_rate,
        "sampling_native_center_positive_rate": native_center_positive_rate,
        "sampling_native_center_negative_abs_m3s": native_center_negative_abs_m3s,
        "sampling_native_center_negative_rate_lead": native_center_negative_rate_lead.tolist(),
        "sampling_native_center_positive_rate_lead": native_center_positive_rate_lead.tolist(),
        "sampling_native_center_negative_abs_lead_m3s": native_center_negative_abs_lead_m3s.tolist(),

        "V35_center_shift_to_direct_mae_ratio": float(native_shift_to_direct_mae),
        "V35_center_shift_to_direct_mae_lead": native_shift_to_direct_mae_lead.tolist(),
        "V35_center_mae_change_pct": float(center_mae_change_pct),
        "V35_center_mae_change_pct_lead": center_mae_change_pct_lead.tolist(),
        "V35_center_worse_rate": center_worse_rate,
        "V35_center_worse_rate_lead": center_worse_rate_lead.tolist(),

        "V35_center_shift_abs_p50_m3s": float(shift_p50),
        "V35_center_shift_abs_p90_m3s": float(shift_p90),
        "V35_center_shift_abs_p95_m3s": float(shift_p95),
        "V35_center_shift_abs_max_m3s": shift_max,
        "V35_center_shift_abs_p90_lead_m3s": shift_p90_lead.tolist(),

        "V35_amplitude_abs_mean_m3s": amplitude_abs_mean,
        "V35_amplitude_abs_p90_m3s": amplitude_abs_p90,
        "V35_amplitude_abs_p95_m3s": amplitude_abs_p95,
        "V35_amplitude_abs_max_m3s": amplitude_abs_max,
        "V35_amplitude_abs_mean_lead_m3s": amplitude_abs_mean_lead.tolist(),
        "V35_amplitude_exceed_rate": amplitude_exceed_rate,
        "V35_amplitude_exceed_rate_lead": amplitude_exceed_rate_lead.tolist(),
        "V35_amplitude_true_abs_mean_m3s": true_correction_abs_mean,
        "V35_amplitude_true_abs_mean_lead_m3s": true_correction_abs_mean_lead.tolist(),
        "V35_amplitude_true_exceed_rate": true_correction_exceed_rate,

        "V35_amplitude_threshold_lead_m3s": (
            reference_thresholds.tolist() if reference_thresholds is not None else None
        ),

        "sampling_flow_spread": float(
            sampling_flow_spread
        ),
        "sampling_flow_ssr": float(
            sampling_flow_ssr
        ),

        "sampling_flow_spread_lead": (
            sampling_flow_spread_lead.tolist()
        ),

        "sampling_flow_rmse_lead": (
            sampling_flow_rmse_lead.tolist()
        ),

        "sampling_flow_ssr_lead": (
            sampling_flow_ssr_lead.tolist()
        ),

        "sampling_flow_minmax_coverage": float(
            sampling_flow_minmax_coverage
        ),

        "sampling_flow_minmax_expected_coverage": float(
            sampling_flow_minmax_expected_coverage
        ),

        "sampling_flow_minmax_coverage_lead": (
            sampling_flow_minmax_coverage_lead.tolist()
        ),

        "sampling_flow_coverage80": float(
            sampling_flow_coverage80
        ),

        "sampling_flow_coverage80_lead": (
            sampling_flow_coverage80_lead.tolist()
        ),

        "sampling_flow_coverage90": float(
            sampling_flow_coverage90
        ),

        "sampling_flow_coverage90_lead": (
            sampling_flow_coverage90_lead.tolist()
        ),

        "sampling_flow_rank_histogram": list(
            sampling_flow_rank_histogram
        ),

        "sampling_flow_bias": float(
            sampling_flow_bias
        ),
    }
    if direct_initial_comparison is not None:
        sampling_metrics["direct_initial_comparison"] = direct_initial_comparison

    if is_main_process():
        delta_corr_lead_text = (
            "["
            + ", ".join(
                "nan"
                if not np.isfinite(value)
                else f"{value:.4f}"
                for value in delta_flow_corr_lead
            )
            + "]"
        )

        conditional_corr_lead_text = (
            "["
            + ", ".join(
                "nan"
                if not np.isfinite(value)
                else f"{value:.4f}"
                for value in conditional_corr_lead
            )
            + "]"
        )

        conditional_slope_lead_text = (
            "["
            + ", ".join(
                "nan"
                if not np.isfinite(value)
                else f"{value:.4f}"
                for value in conditional_slope_lead
            )
            + "]"
        )

        ensemble_corr_lead_text = (
            "["
            + ", ".join(
                "nan"
                if not np.isfinite(value)
                else f"{value:.4f}"
                for value in ensemble_flow_corr_lead
            )
            + "]"
        )

        direct_corr_lead_text = (
            "["
            + ", ".join(
                "nan"
                if not np.isfinite(value)
                else f"{value:.4f}"
                for value in direct_flow_corr_lead
            )
            + "]"
        )

        ssr_lead_text = (
            "["
            + ", ".join(
                f"{float(value):.4f}"
                for value in sampling_flow_ssr_lead
            )
            + "]"
        )

        minmax_coverage_lead_text = (
            "["
            + ", ".join(
                f"{float(value):.3f}"
                for value in sampling_flow_minmax_coverage_lead
            )
            + "]"
        )

        coverage80_lead_text = (
            "["
            + ", ".join(
                f"{float(value):.3f}"
                for value in sampling_flow_coverage80_lead
            )
            + "]"
        )

        coverage90_lead_text = (
            "["
            + ", ".join(
                f"{float(value):.3f}"
                for value in sampling_flow_coverage90_lead
            )
            + "]"
        )

        print(
            "[selftest_sampling_summary] "
            f"epoch={epoch} "
            f"samples={len(all_sample_ids)} "
            f"members={selftest_num_members} "
            f"v_ens/direct="
            f"{sampling_v_mae:.6e}/"
            f"{sampling_direct_v_mae:.6e} "
            f"flow_ens/direct/ratio/delta="
            f"{sampling_flow_mae:.6e}/"
            f"{sampling_direct_flow_mae:.6e}/"
            f"{sampling_flow_ratio:.4f}/"
            f"{sampling_flow_mae_improve:.6e} "
            f"native_center_bias/abs_m3s="
            f"{native_delta_bias:.6e}/{native_delta_abs:.6e} "
            f"center_corr_ens/direct/delta="
            f"{sampling_flow_corr:.4f}/"
            f"{sampling_direct_flow_corr:.4f}/"
            f"{sampling_delta_flow_corr:.4f} "
            f"conditional_corr/slope="
            f"{sampling_conditional_corr:.4f}/"
            f"{sampling_conditional_slope:.4f} "
            f"crps/fair_crps="
            f"{sampling_flow_crps:.6e}/{sampling_flow_fair_crps:.6e} "
            f"spread/rmse/ssr="
            f"{sampling_flow_spread:.6e}/"
            f"{sampling_flow_rmse:.6e}/"
            f"{sampling_flow_ssr:.4f} "
            f"bias={sampling_flow_bias:.6e} "
            "role=sanity_check_only",
            flush=True,
        )

        print(
            "[selftest_center_leads] "
            f"epoch={epoch} "
            f"corr_ens_lead={ensemble_corr_lead_text} "
            f"corr_direct_lead={direct_corr_lead_text} "
            f"delta_corr_lead={delta_corr_lead_text} "
            f"conditional_corr_lead="
            f"{conditional_corr_lead_text} "
            f"conditional_slope_lead="
            f"{conditional_slope_lead_text}",
            flush=True,
        )

        print(
            "[V35_native_center_leads] "
            f"epoch={epoch} "
            f"shift_lead_m3s={native_delta_lead.tolist()} "
            f"shift_abs_lead_m3s={native_delta_abs_lead.tolist()} "
            "native_ddim=true", flush=True,
        )
        print(
            "[selftest_ukt_center_protection] "
            f"epoch={epoch} "
            f"negative_rate={native_center_negative_rate:.4f} "
            f"positive_rate={native_center_positive_rate:.4f} "
            f"negative_abs_m3s={native_center_negative_abs_m3s:.6e} "
            f"negative_rate_lead={native_center_negative_rate_lead.tolist()} "
            f"positive_rate_lead={native_center_positive_rate_lead.tolist()} "
            f"negative_abs_lead_m3s={native_center_negative_abs_lead_m3s.tolist()} "
            f"corr_center_lead={ensemble_flow_corr_lead} "
            f"corr_finetuned_direct_lead={direct_flow_corr_lead} "
            f"corr_center_minus_direct_lead={delta_flow_corr_lead} "
            f"spread={sampling_flow_spread:.6e} "
            f"ssr={sampling_flow_ssr:.4f} "
            f"coverage80={sampling_flow_coverage80:.4f} "
            f"coverage90={sampling_flow_coverage90:.4f}",
            flush=True,
        )

        print(
            "[V35_center_diagnostic] "
            f"epoch={epoch} "
            f"shift_abs/direct_mae={native_shift_to_direct_mae:.4f} "
            f"center_mae_change_pct={center_mae_change_pct:+.3f} "
            f"center_worse_rate={center_worse_rate:.4f} "
            f"shift_abs_p50/p90/p95/max_m3s="
            f"{shift_p50:.6e}/{shift_p90:.6e}/{shift_p95:.6e}/{shift_max:.6e} "
            f"shift_abs/direct_mae_lead={native_shift_to_direct_mae_lead.tolist()} "
            f"center_mae_change_pct_lead={center_mae_change_pct_lead.tolist()} "
            f"center_worse_rate_lead={center_worse_rate_lead.tolist()} "
            f"shift_abs_p90_lead_m3s={shift_p90_lead.tolist()}",
            flush=True,
        )

        print(
            "[V35_amplitude_diagnostic] "
            f"epoch={epoch} "
            f"member_abs_mean/p90/p95/max_m3s="
            f"{amplitude_abs_mean:.6e}/{amplitude_abs_p90:.6e}/"
            f"{amplitude_abs_p95:.6e}/{amplitude_abs_max:.6e} "
            f"true_abs_mean_m3s={true_correction_abs_mean:.6e} "
            f"member_exceed={amplitude_exceed_rate:.4f} "
            f"true_exceed={true_correction_exceed_rate:.4f} "
            f"threshold_lead_m3s={reference_thresholds.tolist() if reference_thresholds is not None else None} "
            f"member_abs_mean_lead_m3s={amplitude_abs_mean_lead.tolist()} "
            f"true_abs_mean_lead_m3s={true_correction_abs_mean_lead.tolist()} "
            f"member_exceed_lead={amplitude_exceed_rate_lead.tolist()}",
            flush=True,
        )

        print(
            "[selftest_probabilistic] "
            f"epoch={epoch} "
            f"spread/rmse/ssr="
            f"{sampling_flow_spread:.6e}/"
            f"{sampling_flow_rmse:.6e}/"
            f"{sampling_flow_ssr:.4f} "
            f"coverage_minmax/expected="
            f"{sampling_flow_minmax_coverage:.4f}/"
            f"{sampling_flow_minmax_expected_coverage:.4f} "
            f"coverage80/nominal="
            f"{sampling_flow_coverage80:.4f}/0.8000 "
            f"coverage90/nominal="
            f"{sampling_flow_coverage90:.4f}/0.9000 "
            f"rank_hist={sampling_flow_rank_histogram}",
            flush=True,
        )

        print(
            "[selftest_probabilistic_leads] "
            f"epoch={epoch} "
            f"ssr_lead={ssr_lead_text} "
            f"coverage_minmax_lead="
            f"{minmax_coverage_lead_text} "
            f"coverage80_lead={coverage80_lead_text} "
            f"coverage90_lead={coverage90_lead_text}",
            flush=True,
        )

        metrics_path = os.path.join(
            save_path,
            "sampling_validation_metrics.txt",
        )

        # 表头由safe_append_text在文件不存在或为空时自动补充。

        delta_corr_lead_file = ",".join(
            "nan"
            if not np.isfinite(value)
            else f"{value:.8f}"
            for value in delta_flow_corr_lead
        )

        conditional_corr_lead_file = ",".join(
            "nan"
            if not np.isfinite(value)
            else f"{value:.8f}"
            for value in conditional_corr_lead
        )

        conditional_slope_lead_file = ",".join(
            "nan"
            if not np.isfinite(value)
            else f"{value:.8f}"
            for value in conditional_slope_lead
        )

        corr_ens_lead_file = ",".join(
            "nan"
            if not np.isfinite(value)
            else f"{value:.8f}"
            for value in ensemble_flow_corr_lead
        )

        corr_direct_lead_file = ",".join(
            "nan"
            if not np.isfinite(value)
            else f"{value:.8f}"
            for value in direct_flow_corr_lead
        )

        ssr_lead_file = ",".join(
            f"{float(value):.8f}"
            for value in sampling_flow_ssr_lead
        )

        minmax_coverage_lead_file = ",".join(
            f"{float(value):.8f}"
            for value in sampling_flow_minmax_coverage_lead
        )

        coverage80_lead_file = ",".join(
            f"{float(value):.8f}"
            for value in sampling_flow_coverage80_lead
        )

        coverage90_lead_file = ",".join(
            f"{float(value):.8f}"
            for value in sampling_flow_coverage90_lead
        )

        rank_hist_file = ",".join(
            str(int(value))
            for value in sampling_flow_rank_histogram
        )

        safe_append_text(
            metrics_path,
            (
                f"{epoch}\t"
                f"{sampling_v_mae}\t"
                f"{sampling_direct_v_mae}\t"
                f"{sampling_flow_mae}\t"
                f"{sampling_direct_flow_mae}\t"
                f"{sampling_flow_ratio}\t"
                f"{sampling_flow_mae_improve}\t"
                f"{sampling_flow_corr}\t"
                f"{sampling_direct_flow_corr}\t"
                f"{sampling_delta_flow_corr}\t"
                f"{sampling_conditional_corr}\t"
                f"{sampling_conditional_slope}\t"
                f"{sampling_flow_fair_crps}\t"
                f"{sampling_flow_spread}\t"
                f"{sampling_flow_rmse}\t"
                f"{sampling_flow_ssr}\t"
                f"{sampling_flow_minmax_coverage}\t"
                f"{sampling_flow_minmax_expected_coverage}\t"
                f"{sampling_flow_coverage80}\t"
                f"{sampling_flow_coverage90}\t"
                f"{sampling_flow_bias}\t"
                f"{corr_ens_lead_file}\t"
                f"{corr_direct_lead_file}\t"
                f"{delta_corr_lead_file}\t"
                f"{conditional_corr_lead_file}\t"
                f"{conditional_slope_lead_file}\t"
                f"{ssr_lead_file}\t"
                f"{minmax_coverage_lead_file}\t"
                f"{coverage80_lead_file}\t"
                f"{coverage90_lead_file}\t"
                f"{rank_hist_file}\n"
            ),
            header=(
                "epoch\tv_mae\tdirect_v_mae\t"
                "flow_mae\tdirect_flow_mae\tflow_ratio\t"
                "flow_mae_improve\t"
                "flow_corr\tdirect_flow_corr\tdelta_flow_corr\t"
                "conditional_corr\tconditional_slope\t"
                "flow_fair_crps\tspread\trmse\tssr\t"
                "minmax_coverage\tminmax_expected\t"
                "coverage80\tcoverage90\tbias\t"
                "corr_ens_lead\tcorr_direct_lead\t"
                "delta_flow_corr_lead\t"
                "conditional_corr_lead\t"
                "conditional_slope_lead\t"
                "ssr_lead\tminmax_coverage_lead\t"
                "coverage80_lead\tcoverage90_lead\t"
                "rank_hist\n"
            ),
        )

    if step_diag is not None:
        print_v27_step_diagnostics(
            step_diag,
            epoch,
        )

    if model_was_training:
        model.train()

    return sampling_metrics

def _direct_flow_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _initial_direct_flow_fingerprint(
    split_name, sample_ids, max_min_list, h_diff_tensor, output_mask,
):
    frames_stat = os.stat(x_hist_frames_path)
    return {
        "format": "RFV_Vonly_32_initial_direct_flow_v1",
        "split": split_name,
        "sample_count": len(sample_ids),
        "sample_ids_sha256": hashlib.sha256(
            np.asarray(sample_ids, dtype=np.int64).tobytes()
        ).hexdigest(),
        "old_ukt_path": os.path.realpath(ukt_state_dict_path),
        "old_ukt_sha256": _direct_flow_sha256(ukt_state_dict_path),
        "old_ukt_use_amp": bool(old_ukt_use_amp),
        "frames_path": os.path.realpath(x_hist_frames_path),
        "frames_size": frames_stat.st_size,
        "frames_start_idx": int(x_hist_frames_start_idx),
        "input_len": int(input_len),
        "output_len": int(output_len),
        "v_channels": [39, 78],
        "max_min_sha256": hashlib.sha256(
            max_min_list.detach().cpu().float().contiguous().numpy().tobytes()
        ).hexdigest(),
        "h_diff_sha256": hashlib.sha256(
            h_diff_tensor.detach().cpu().float().contiguous().numpy().tobytes()
        ).hexdigest(),
        "mask_sha256": hashlib.sha256(
            output_mask.detach().cpu().float().contiguous().numpy().tobytes()
        ).hexdigest(),
        "flow_definition": "compute_ukt_from_v_phys_masked_V_H37_38_W21_25_depth0_28",
    }


def _load_initial_direct_flow_cache(
    split_name, split_ids, max_min_list, h_diff_tensor, output_mask,
):
    path = os.path.join(
        initial_direct_flow_cache_dir,
        f"initial_direct_flow_{split_name}.pt",
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    expected = _initial_direct_flow_fingerprint(
        split_name, split_ids, max_min_list, h_diff_tensor, output_mask,
    )
    cached_fingerprint = obj.get("fingerprint")
    if not isinstance(cached_fingerprint, dict):
        raise RuntimeError(
            f"initial Direct Flow cache has invalid fingerprint: {path}"
        )

    cached_fingerprint = dict(cached_fingerprint)
    cached_fingerprint.pop("frames_mtime_ns", None)

    if cached_fingerprint != expected:
        different_keys = sorted(
            key for key in (set(cached_fingerprint) | set(expected))
            if cached_fingerprint.get(key) != expected.get(key)
        )
        raise RuntimeError(
            f"initial Direct Flow cache fingerprint mismatch: {path}; "
            f"different_fields={different_keys}"
        )
    ids = [int(i) for i in obj["sample_ids"]]
    if ids != [int(i) for i in split_ids] or len(ids) != len(set(ids)):
        raise RuntimeError(
            f"initial Direct Flow sample IDs mismatch: {path}"
        )
    for key in ("flow_true", "flow_direct_initial"):
        values = torch.as_tensor(obj[key]).float()
        if tuple(values.shape) != (len(ids), int(output_len)):
            raise RuntimeError(
                f"invalid {key} shape in {path}: {tuple(values.shape)}"
            )
        if not torch.isfinite(values).all():
            raise RuntimeError(f"non-finite {key} in {path}")
        obj[key] = values.numpy().astype(np.float64, copy=False)
    if split_name == "valid" and "initial_v12_masked_mse" in obj:
        original_v12_mse = float(obj["initial_v12_masked_mse"])
        if not np.isfinite(original_v12_mse) or original_v12_mse < 0:
            raise RuntimeError("invalid initial_v12_masked_mse in Valid123 cache")

    obj["id_to_pos"] = {sid: i for i, sid in enumerate(ids)}
    return obj


@torch.no_grad()
def run_initial_direct_flow_cache():
    """仅缓存三套split的初始Direct/True UKT Flow，不构建扩散模型。"""
    for path in (ukt_state_dict_path, x_hist_frames_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    split_config = get_data_splits()
    for split_name, expected_count in (
        ("train", 2021), ("valid", 313), ("test", 225)
    ):
        actual_count = len(split_config[f"{split_name}_sample_ids"])
        if actual_count != expected_count:
            raise RuntimeError(
                f"unexpected {split_name} sample count: "
                f"{actual_count} != {expected_count}"
            )

    map_tensor = torch.as_tensor(
        scipy.io.loadmat(get_path(
            DATA_01_DIRECTORY, "UKT", "soda_whole", "tool_data", "soda_map.mat",
        ))["map"], dtype=torch.float64, device=device,
    )
    h_diff_tensor = torch.as_tensor(
        torch.load(get_path(
            DATA_01_DIRECTORY, "UKT", "soda_whole", "tool_data", "h_diff.pt",
        )), dtype=torch.float32, device=device,
    )
    max_min_list = torch.as_tensor(
        torch.load(get_path(
            DATA_01_DIRECTORY, "UKT", "soda_whole", "tool_data", "max_min_list_soda.pt",
        )), dtype=torch.float32, device=device,
    )

    output_mask = build_output_mask_from_map(map_tensor).to(device)
    old_ukt = build_frozen_old_ukt(ukt_state_dict_path, map_tensor)
    old_ukt.requires_grad_(False)
    old_ukt.eval()

    if is_main_process():
        os.makedirs(initial_direct_flow_cache_dir, exist_ok=True)
    if distributed:
        dist.barrier()

    for split_name in ("train", "valid", "test"):
        sample_ids = list(split_config[f"{split_name}_sample_ids"])
        dataset = RFV1FieldResidualDataset(
            sample_ids=sample_ids,
            x_hist_frames_path=x_hist_frames_path,
            x_hist_frames_start_idx=x_hist_frames_start_idx,
            input_len=input_len, output_len=output_len,
        )
        sampler = (
            NoPaddingDistributedEvalSampler(dataset, world_size, rank)
            if distributed else None
        )
        loader = DataLoader(
            dataset, sampler=sampler, shuffle=False,
            batch_size=direct_flow_cache_batch_size,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

        local_ids, local_true, local_direct = [], [], []
        local_v_sq_sum = 0.0
        local_v_ocean_count = 0.0

        for x_hist, y_true, batch_ids, _profile in tqdm(
            loader, desc=f"initial direct flow {split_name}",
            disable=not is_main_process(),
        ):
            x_hist = x_hist.to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            y_true = y_true.to(
                device=device, dtype=torch.float32, non_blocking=True
            )

            y_base, _ = run_frozen_old_ukt_conditions(old_ukt, x_hist)
            v_mask = mask5_from_output_mask(
                output_mask, y_base[:, :, 39:78]
            )
            v_true = anti_normalize_v_field(
                y_true, max_min_list
            ) * v_mask
            v_direct = anti_normalize_v_field(
                y_base, max_min_list
            ) * v_mask

            true_flow = compute_ukt_from_v_phys(
                v_true, h_diff_tensor
            )
            direct_flow = compute_ukt_from_v_phys(
                v_direct, h_diff_tensor
            )

            if not torch.isfinite(true_flow).all() or not torch.isfinite(direct_flow).all():
                raise RuntimeError(
                    f"non-finite initial Direct Flow: {split_name}"
                )

            v_error = (
                y_base[:, :, 39:78].float() - y_true[:, :, 39:78].float()
            )
            v_weight = v_mask.expand_as(v_error)
            local_v_sq_sum += float((v_error.square() * v_weight).sum().item())
            local_v_ocean_count += float(v_weight.sum().item())

            local_ids.extend(int(sid) for sid in batch_ids.tolist())
            local_true.append(true_flow.cpu())
            local_direct.append(direct_flow.cpu())

        payload = (
            local_ids,
            torch.cat(local_true) if local_true else torch.empty(0, output_len),
            torch.cat(local_direct) if local_direct else torch.empty(0, output_len),
            local_v_sq_sum,
            local_v_ocean_count,
        )

        if distributed:
            parts = [None] * world_size
            dist.all_gather_object(parts, payload)
        else:
            parts = [payload]

        if is_main_process():
            ids = [int(sid) for part in parts for sid in part[0]]
            values_true = torch.cat(
                [part[1] for part in parts], dim=0
            )
            values_direct = torch.cat(
                [part[2] for part in parts], dim=0
            )
            total_v_sq_sum = sum(float(part[3]) for part in parts)
            total_v_ocean_count = sum(float(part[4]) for part in parts)
            if total_v_ocean_count <= 0:
                raise RuntimeError("initial Direct V12 has no valid ocean points")
            initial_v12_masked_mse = total_v_sq_sum / total_v_ocean_count

            if (
                len(ids) != len(sample_ids)
                or len(ids) != len(set(ids))
                or set(ids) != set(sample_ids)
            ):
                raise RuntimeError(
                    f"incomplete initial Direct Flow split: {split_name}"
                )

            id_pos = {sid: i for i, sid in enumerate(ids)}
            order = [id_pos[sid] for sid in sample_ids]

            obj = {
                "sample_ids": sample_ids,
                "flow_true": values_true[order].contiguous(),
                "flow_direct_initial": values_direct[order].contiguous(),
                "initial_v12_masked_mse": float(initial_v12_masked_mse),
                "fingerprint": _initial_direct_flow_fingerprint(
                    split_name, sample_ids, max_min_list,
                    h_diff_tensor, output_mask,
                ),
            }

            out_path = os.path.join(
                initial_direct_flow_cache_dir,
                f"initial_direct_flow_{split_name}.pt",
            )
            safe_torch_save(
                obj,
                out_path,
                label=f"initial_direct_flow:{split_name}",
            )
            print(
                f"[initial_direct_flow_cache] split={split_name} "
                f"samples={len(sample_ids)} path={out_path}",
                flush=True,
            )

        if distributed:
            dist.barrier()


def _selftest_initial_direct_comparison(
    sample_ids, flow_true_all, flow_base_all, initial_cache, epoch,
):
    """只在既有Selftest的固定样本上做配对，不额外运行old UKT。"""
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("duplicate Selftest sample IDs")

    positions = [
        initial_cache["id_to_pos"][int(sid)] for sid in sample_ids
    ]
    cached_true = initial_cache["flow_true"][positions]
    initial_flow = initial_cache["flow_direct_initial"][positions]

    if not np.allclose(
        flow_true_all, cached_true, rtol=1e-5, atol=1.0
    ):
        raise RuntimeError(
            "Selftest true Flow differs from cached true Flow"
        )

    true_flow = cached_true
    initial_error = initial_flow - true_flow
    current_error = flow_base_all - true_flow

    initial_mae_lead = np.mean(np.abs(initial_error), axis=0)
    current_mae_lead = np.mean(np.abs(current_error), axis=0)

    initial_mae = float(initial_mae_lead.mean())
    current_mae = float(current_mae_lead.mean())

    initial_corr_lead = [
        _selftest_safe_corr_1d(initial_flow[:, lead], true_flow[:, lead])
        for lead in range(output_len)
    ]
    current_corr_lead = [
        _selftest_safe_corr_1d(flow_base_all[:, lead], true_flow[:, lead])
        for lead in range(output_len)
    ]
    corr_delta_lead = [
        float(cur - orig) if np.isfinite(cur) and np.isfinite(orig)
        else float("nan")
        for orig, cur in zip(initial_corr_lead, current_corr_lead)
    ]
    initial_corr_mean = _selftest_nanmean(initial_corr_lead)
    current_corr_mean = _selftest_nanmean(current_corr_lead)
    initial_corr_7_12 = _selftest_nanmean(initial_corr_lead[6:12])
    current_corr_7_12 = _selftest_nanmean(current_corr_lead[6:12])

    comparison = {
        "initial_direct_flow_mae": initial_mae,
        "current_direct_flow_mae": current_mae,
        "current_minus_initial": current_mae - initial_mae,
        "improvement_rate_percent": (
            100.0 * (initial_mae - current_mae) / initial_mae
            if initial_mae > 0 else float("nan")
        ),
        "initial_direct_flow_bias": float(initial_error.mean()),
        "current_direct_flow_bias": float(current_error.mean()),
        "initial_direct_flow_mae_lead": initial_mae_lead.tolist(),
        "current_direct_flow_mae_lead": current_mae_lead.tolist(),
        "initial_direct_flow_corr_lead": initial_corr_lead,
        "current_direct_flow_corr_lead": current_corr_lead,
        "current_minus_initial_corr_lead": corr_delta_lead,
        "initial_direct_flow_corr_mean": initial_corr_mean,
        "current_direct_flow_corr_mean": current_corr_mean,
        "current_minus_initial_corr_mean": current_corr_mean - initial_corr_mean,
        "initial_direct_flow_corr_lead7_12": initial_corr_7_12,
        "current_direct_flow_corr_lead7_12": current_corr_7_12,
        "current_minus_initial_corr_lead7_12": current_corr_7_12 - initial_corr_7_12,
        "current_vs_initial_abs_change": float(
            np.mean(np.abs(flow_base_all - initial_flow))
        ),
    }

    print(
        f"[selftest_direct_before_after] epoch={epoch} samples={len(sample_ids)} "
        f"initial_mae={initial_mae:.6e} current_mae={current_mae:.6e} "
        f"current_minus_initial={comparison['current_minus_initial']:.6e} "
        f"improve_pct={comparison['improvement_rate_percent']:.4f} "
        f"bias_initial/current={comparison['initial_direct_flow_bias']:.6e}/"
        f"{comparison['current_direct_flow_bias']:.6e} "
        f"abs_change={comparison['current_vs_initial_abs_change']:.6e} "
        f"mae_lead_initial={initial_mae_lead.tolist()} "
        f"mae_lead_current={current_mae_lead.tolist()}",
        flush=True,
    )
    print(
        "[selftest_direct_corr_before_after] "
        f"epoch={epoch} samples={len(sample_ids)} "
        f"initial_corr_mean={initial_corr_mean:.6f} "
        f"finetuned_corr_mean={current_corr_mean:.6f} "
        f"delta_corr_mean={current_corr_mean - initial_corr_mean:+.6f} "
        f"initial_corr_lead7_12={initial_corr_7_12:.6f} "
        f"finetuned_corr_lead7_12={current_corr_7_12:.6f} "
        f"delta_corr_lead7_12={current_corr_7_12 - initial_corr_7_12:+.6f} "
        f"initial_corr_lead={initial_corr_lead} "
        f"finetuned_corr_lead={current_corr_lead} "
        f"delta_corr_lead={corr_delta_lead} "
        "source=Valid_selftest_fixed_subset",
        flush=True,
    )

    safe_append_text(
        os.path.join(save_path, "selftest_direct_before_after.jsonl"),
        json.dumps(
            {
                "epoch": int(epoch),
                "split": str(selftest_split),
                "sample_ids": list(sample_ids),
                **comparison,
            },
            ensure_ascii=False,
        ) + "\n",
    )

    return comparison


# =============================================================================
# 8. Train / valid
# =============================================================================

def _v31_flow_cache_fingerprint(
    split_config,
    max_min_list,
    h_diff_tensor,
    output_mask,
):
    # 记录决定Flow标签数值的关键数据和模型信息。
    ckpt_stat = os.stat(ukt_state_dict_path)
    frame_stat = os.stat(x_hist_frames_path)

    return {
        "format": "RFV_Vonly_31_total_ukt_flow_v1",
        "old_ukt_path": os.path.realpath(ukt_state_dict_path),
        "old_ukt_size": ckpt_stat.st_size,
        "old_ukt_mtime_ns": ckpt_stat.st_mtime_ns,
        "old_ukt_use_amp": bool(old_ukt_use_amp),
        "frames_path": os.path.realpath(x_hist_frames_path),
        "frames_size": frame_stat.st_size,
        "frames_start_idx": int(x_hist_frames_start_idx),
        "input_len": int(input_len),
        "output_len": int(output_len),
        "split_ids": {
            name: list(split_config[f"{name}_sample_ids"])
            for name in ("train", "valid", "test")
        },
        "max_min": max_min_list.detach().cpu().float().reshape(-1),
        "h_diff": h_diff_tensor.detach().cpu().float().reshape(-1),
        "mask_sha256": hashlib.sha256(
            output_mask.detach().cpu().contiguous().numpy().tobytes()
        ).hexdigest(),
        "flow_definition": (
            "masked_phys_residual_V_at_H37_38_W21_25_depth0_28"
        ),
    }


def _v31_build_flow_label_cache(
    datasets,
    old_ukt,
    max_min_list,
    h_diff_tensor,
    output_mask,
    fingerprint,
):
    # 每个DDP rank只计算自己负责的样本，不进行补样。
    all_splits = {}

    for split_name, dataset in datasets.items():
        sampler = NoPaddingDistributedEvalSampler(
            dataset,
            world_size,
            rank,
        ) if distributed else None

        loader = DataLoader(
            dataset,
            batch_size=flow_stats_batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
        )

        local_ids = []
        local_flow = []

        for x_hist, y_true, sample_ids, _profile in tqdm(
            loader,
            desc=f"build flow labels {split_name}",
            disable=not is_main_process(),
        ):
            x_hist = x_hist.to(
                device,
                non_blocking=True,
            ).float()

            y_true = y_true.to(
                device,
                non_blocking=True,
            ).float()

            with torch.no_grad():
                y_base, _ = run_frozen_old_ukt_conditions(
                    old_ukt=old_ukt,
                    x_hist=x_hist,
                )

                residual = (
                    anti_normalize_v_field(
                        y_true,
                        max_min_list,
                    ).float()
                    - anti_normalize_v_field(
                        y_base,
                        max_min_list,
                    ).float()
                )

                residual = (
                    residual
                    * mask5_from_output_mask(
                        output_mask,
                        residual,
                    )
                )

                flow = compute_ukt_from_v_phys(
                    residual,
                    h_diff_tensor,
                )

                if not torch.isfinite(flow).all():
                    raise RuntimeError(
                        f"Non-finite Flow labels in {split_name}"
                    )

            local_ids.extend(
                int(x)
                for x in sample_ids.tolist()
            )

            local_flow.append(
                flow.detach().cpu()
            )

        if local_flow:
            local_flow = torch.cat(
                local_flow,
                dim=0,
            )
        else:
            local_flow = torch.empty(
                (0, output_len),
                dtype=torch.float32,
            )

        payload = (
            local_ids,
            local_flow,
        )

        if distributed:
            gathered = [
                None
                for _ in range(world_size)
            ]

            dist.all_gather_object(
                gathered,
                payload,
            )
        else:
            gathered = [payload]

        if is_main_process():
            id_parts = [
                sample_id
                for ids, _ in gathered
                for sample_id in ids
            ]

            flow_parts = torch.cat(
                [
                    values
                    for _, values in gathered
                ],
                dim=0,
            )

            if len(id_parts) != len(set(id_parts)):
                raise RuntimeError(
                    f"Duplicate sample IDs in {split_name} cache"
                )

            id_to_pos = {
                sid: index
                for index, sid in enumerate(id_parts)
            }

            ordered_ids = list(dataset.sample_ids)

            if set(id_parts) != set(ordered_ids):
                raise RuntimeError(
                    f"Incomplete sample IDs in {split_name} cache"
                )

            ordered_flow = torch.stack(
                [
                    flow_parts[id_to_pos[sid]]
                    for sid in ordered_ids
                ],
                dim=0,
            ).contiguous().float()

            all_splits[split_name] = {
                "sample_ids": torch.tensor(
                    ordered_ids,
                    dtype=torch.long,
                ),
                "delta_flow_true": ordered_flow,
            }

    # 仅使用Train标签计算归一化统计量。
    if is_main_process():
        train_values = (
            all_splits["train"]["delta_flow_true"]
            .double()
        )

        mean = train_values.mean(
            dim=0,
        ).float()

        std = train_values.std(
            dim=0,
            unbiased=False,
        ).float()

        if (
            not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or bool((std <= 0).any().item())
        ):
            raise RuntimeError(
                "Invalid train-only Flow mean/std"
            )

        output = {
            "fingerprint": fingerprint,
            "splits": all_splits,
            "train_mean": mean,
            "train_std": std,
        }

        os.makedirs(
            os.path.dirname(flow_label_cache_path),
            exist_ok=True,
        )

        safe_torch_save(
            output,
            flow_label_cache_path,
            label="flow_label_cache",
        )

        print(
            f"[V31_Flow_cache] created {flow_label_cache_path}",
            flush=True,
        )

    if distributed:
        dist.barrier()


def _v31_load_flow_label_cache(fingerprint):
    if not os.path.isfile(flow_label_cache_path):
        raise FileNotFoundError(
            "V31 Flow cache missing. "
            "First run --flow_label_cache_mode build: "
            + flow_label_cache_path
        )

    try:
        cache = torch.load(
            flow_label_cache_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        cache = torch.load(
            flow_label_cache_path,
            map_location="cpu",
        )

    expected = fingerprint
    recorded = cache.get("fingerprint")
    if isinstance(recorded, dict):
        recorded = dict(recorded)
        recorded.pop("frames_mtime_ns", None)

    if (
        not isinstance(recorded, dict)
        or set(recorded) != set(expected)
    ):
        raise RuntimeError(
            "V31 Flow cache metadata is incompatible"
        )

    for key, expected_value in expected.items():
        actual = recorded[key]

        if torch.is_tensor(expected_value):
            equal = torch.equal(
                actual,
                expected_value,
            )
        else:
            equal = actual == expected_value

        if not equal:
            raise RuntimeError(
                f"V31 Flow cache mismatch: {key}"
            )

    for split in ("train", "valid", "test"):
        part = cache["splits"][split]
        ids = part["sample_ids"]
        values = part["delta_flow_true"]

        if (
            ids.tolist() != expected["split_ids"][split]
            or tuple(values.shape) != (len(ids), output_len)
            or not torch.isfinite(values).all()
        ):
            raise RuntimeError(
                f"Invalid Flow label contents for {split}"
            )

    if (
        tuple(cache["train_mean"].shape) != (output_len,)
        or tuple(cache["train_std"].shape) != (output_len,)
        or not torch.isfinite(cache["train_mean"]).all()
        or not torch.isfinite(cache["train_std"]).all()
        or bool((cache["train_std"] <= 0).any().item())
    ):
        raise RuntimeError(
            "Invalid train-only Flow cache mean/std"
        )

    return cache


@torch.no_grad()
def _v31_audit_flow_label_samples(
    cache,
    datasets,
    old_ukt,
    max_min_list,
    h_diff_tensor,
    output_mask,
):
    """按标签构建时相同的rank/batch划分，复算各split首末batch。"""
    if not is_main_process():
        return

    for name in ("train", "valid", "test"):
        dataset = datasets[name]
        part = cache["splits"][name]
        cache_ids = [int(x) for x in part["sample_ids"].tolist()]
        id_to_pos = {sid: idx for idx, sid in enumerate(cache_ids)}

        # 构建阶段的NoPaddingDistributedEvalSampler在rank0上
        # 正好取dataset的0, world_size, 2*world_size ...号位置。
        if distributed:
            local_indices = list(range(rank, len(dataset), world_size))
        else:
            local_indices = list(range(len(dataset)))

        if not local_indices:
            raise RuntimeError(f"No audit samples available for {name}")

        # 选取与构建阶段严格一致的第一个及最后一个batch。
        last_start = (
            (len(local_indices) - 1) // flow_stats_batch_size
        ) * flow_stats_batch_size
        batch_starts = sorted(set([0, last_start]))
        max_matched_abs = 0.0
        singleton_abs_max = None
        audited_ids = []

        for batch_start in batch_starts:
            positions = local_indices[
                batch_start:batch_start + flow_stats_batch_size
            ]
            items = [dataset[position] for position in positions]
            sample_ids = [int(item[2]) for item in items]
            audited_ids.extend(sample_ids)

            x_hist = torch.stack(
                [item[0] for item in items], dim=0
            ).to(device).float()
            y_true = torch.stack(
                [item[1] for item in items], dim=0
            ).to(device).float()

            y_base, _ = run_frozen_old_ukt_conditions(
                old_ukt, x_hist
            )
            residual = (
                anti_normalize_v_field(y_true, max_min_list).float()
                - anti_normalize_v_field(y_base, max_min_list).float()
            )
            residual = residual * mask5_from_output_mask(
                output_mask, residual
            )
            online = compute_ukt_from_v_phys(
                residual, h_diff_tensor
            ).detach().cpu().float()
            cached = torch.stack(
                [part["delta_flow_true"][id_to_pos[sid]]
                 for sid in sample_ids],
                dim=0,
            ).float()

            abs_error = (online - cached).abs()
            max_matched_abs = max(
                max_matched_abs, float(abs_error.max().item())
            )

            if not torch.allclose(online, cached, rtol=2e-5, atol=100.0):
                tolerance = 100.0 + 2e-5 * cached.abs()
                bad = (abs_error > tolerance).nonzero(as_tuple=False)
                bad_sample, bad_lead = [int(x) for x in bad[0].tolist()]
                delta_in_sigma = (
                    abs_error / cache["train_std"].float().view(1, -1)
                ).max().item()
                raise RuntimeError(
                    f"V31 {name} Flow cache audit failed with matched batch: "
                    f"sample_id={sample_ids[bad_sample]}, "
                    f"lead={bad_lead + 1}, "
                    f"cached={cached[bad_sample, bad_lead].item():.8e}, "
                    f"online={online[bad_sample, bad_lead].item():.8e}, "
                    f"max_abs={abs_error.max().item():.4f}, "
                    f"max_abs_in_train_sigma={delta_in_sigma:.6e}, "
                    f"build_batch_size={flow_stats_batch_size}"
                )

            # 单样本重新推理只作为Batch敏感性诊断，不作为缓存一致性断言。
            if batch_start == 0:
                single_y_base, _ = run_frozen_old_ukt_conditions(
                    old_ukt, x_hist[:1]
                )
                single_residual = (
                    anti_normalize_v_field(y_true[:1], max_min_list).float()
                    - anti_normalize_v_field(single_y_base, max_min_list).float()
                )
                single_residual = (
                    single_residual
                    * mask5_from_output_mask(output_mask, single_residual)
                )
                singleton_flow = compute_ukt_from_v_phys(
                    single_residual, h_diff_tensor
                ).detach().cpu().float()
                singleton_abs_max = float(
                    (singleton_flow - cached[:1]).abs().max().item()
                )

        print(
            f"[V31_Flow_cache_audit] split={name} "
            f"sample_ids={audited_ids} "
            f"build_batch_size={flow_stats_batch_size} "
            f"matched_batch_max_abs={max_matched_abs:.4f} "
            f"single_sample_max_abs={singleton_abs_max:.4f} "
            "status=passed",
            flush=True,
        )

    print(
        "[V31_Flow_cache] matched-batch Train/Valid/Test sample audits passed",
        flush=True,
    )


def _v31_precompute_all_flow_labels(
    old_ukt,
    max_min_list,
    h_diff_tensor,
    output_mask,
):
    """仅构建或核验Flow缓存，不初始化/训练扩散模型。"""
    splits = get_data_splits()
    datasets = {
        name: RFV1FieldResidualDataset(
            sample_ids=splits[f"{name}_sample_ids"],
            x_hist_frames_path=x_hist_frames_path,
            x_hist_frames_start_idx=x_hist_frames_start_idx,
            input_len=input_len,
            output_len=output_len,
        )
        for name in ("train", "valid", "test")
    }
    fingerprint = _v31_flow_cache_fingerprint(
        splits, max_min_list, h_diff_tensor, output_mask
    )

    # 上次运行可能已生成完整缓存，只是之后的审计失败。
    # 首先核实缓存格式、数据指纹、完整sample_id和训练统计量。
    has_cache = os.path.isfile(flow_label_cache_path)
    if distributed:
        decision = [has_cache if is_main_process() else None]
        dist.broadcast_object_list(decision, src=0)
        has_cache = bool(decision[0])

    if has_cache:
        cache = _v31_load_flow_label_cache(fingerprint)
        if is_main_process():
            print(
                "[V31_Flow_cache] existing cache found; "
                "metadata and contents validated, skip recomputation",
                flush=True,
            )
    else:
        _v31_build_flow_label_cache(
            datasets, old_ukt, max_min_list, h_diff_tensor,
            output_mask, fingerprint,
        )
        cache = _v31_load_flow_label_cache(fingerprint)

    _v31_audit_flow_label_samples(
        cache, datasets, old_ukt, max_min_list,
        h_diff_tensor, output_mask,
    )
    if distributed:
        dist.barrier()
    if is_main_process():
        counts = {
            name: len(cache["splits"][name]["sample_ids"])
            for name in ("train", "valid", "test")
        }
        print(
            f"[V31_Flow_cache] completed counts={counts} "
            f"total={sum(counts.values())} "
            f"path={flow_label_cache_path}",
            flush=True,
        )


def _v31_resolve_flow_assembly(
    cache,
    default_train_ids,
    default_valid_ids,
):
    """
    V31 Flow标签拼装。

    直接读取文件顶部：
        FLOW_LABEL_ASSEMBLY_CONFIG

    不读取外部JSON。

    原始标签库包含Train/Valid/Test全部sample_id。
    正式训练和验证根据配置选择输入样本，
    再使用输入sample_id找到对应的Flow标签。

    默认:
        label_sample_id = input_sample_id

    Oracle研究实验:
        可以使用flow_label_overrides修改标签映射，
        但必须显式允许并标记实验。
    """

    label_bank = {}
    source_splits = {}

    for name in ("train", "valid", "test"):
        part = cache["splits"][name]

        for sid, label in zip(
            part["sample_ids"].tolist(),
            part["delta_flow_true"].unbind(0),
        ):
            sid = int(sid)

            if sid in label_bank:
                raise ValueError(
                    f"Duplicate global sample_id={sid}"
                )

            label_bank[sid] = label
            source_splits[sid] = name

    config = FLOW_LABEL_ASSEMBLY_CONFIG

    allowed_keys = {
        "train_sample_ids",
        "valid_sample_ids",
        "flow_label_overrides",
        "allow_oracle_leakage",
    }

    if (
        not isinstance(config, dict)
        or set(config) != allowed_keys
    ):
        raise ValueError(
            "FLOW_LABEL_ASSEMBLY_CONFIG keys must be exactly "
            f"{sorted(allowed_keys)}"
        )

    def resolve_input_ids(
        key,
        default_ids,
    ):
        supplied = config[key]

        if supplied is None:
            ids = [
                int(x)
                for x in default_ids
            ]

        elif isinstance(
            supplied,
            (range, list, tuple),
        ):
            ids = [
                int(x)
                for x in supplied
            ]

        else:
            raise TypeError(
                f"{key} must be None, range, list or tuple"
            )

        if (
            not ids
            or len(ids) != len(set(ids))
        ):
            raise ValueError(
                f"{key} must be nonempty and unique"
            )

        missing = (
            set(ids)
            - set(label_bank)
        )

        if missing:
            raise ValueError(
                f"{key} contains unknown IDs: "
                f"{sorted(missing)[:10]}"
            )

        return ids

    train_ids = resolve_input_ids(
        "train_sample_ids",
        default_train_ids,
    )

    valid_ids = resolve_input_ids(
        "valid_sample_ids",
        default_valid_ids,
    )

    if set(train_ids) & set(valid_ids):
        raise ValueError(
            "Train and Valid input sample IDs overlap"
        )

    source_overrides = config[
        "flow_label_overrides"
    ]

    if not isinstance(source_overrides, dict):
        raise TypeError(
            "flow_label_overrides must be a dict"
        )

    overrides = {
        int(src): int(dst)
        for src, dst in source_overrides.items()
    }

    if len(overrides) != len(source_overrides):
        raise ValueError(
            "Duplicate input IDs after integer conversion"
        )

    selected_ids = (
        set(train_ids)
        | set(valid_ids)
    )

    if set(overrides) - selected_ids:
        raise ValueError(
            "Flow overrides contain input IDs "
            "outside selected datasets"
        )

    if set(overrides.values()) - set(label_bank):
        raise ValueError(
            "Flow overrides contain unknown "
            "target label sample IDs"
        )

    allow_oracle = config[
        "allow_oracle_leakage"
    ]

    if type(allow_oracle) is not bool:
        raise TypeError(
            "allow_oracle_leakage must be True or False"
        )

    nonstandard = (
        any(
            source_splits[sid] != "train"
            for sid in train_ids
        )
        or any(
            source_splits[sid] != "valid"
            for sid in valid_ids
        )
        or any(
            overrides.get(sid, sid) != sid
            for sid in train_ids + valid_ids
        )
    )

    if nonstandard and not allow_oracle:
        raise RuntimeError(
            "Nonstandard input/label mapping is an "
            "Oracle/Leakage experiment; "
            "set allow_oracle_leakage=True in "
            "FLOW_LABEL_ASSEMBLY_CONFIG"
        )

    if (
        nonstandard
        and "ORACLE_LEAKAGE_NOT_FORECAST" not in code_version
    ):
        raise RuntimeError(
            "Nonstandard Flow assembly requires "
            "ORACLE_LEAKAGE_NOT_FORECAST "
            "in --code_version"
        )

    train_lookup = {
        sid: label_bank[
            overrides.get(sid, sid)
        ]
        for sid in train_ids
    }

    valid_lookup = {
        sid: label_bank[
            overrides.get(sid, sid)
        ]
        for sid in valid_ids
    }

    if is_main_process():
        print(
            "[V31_Flow_assembly] "
            f"train={len(train_ids)} "
            f"valid={len(valid_ids)} "
            f"overrides={len(overrides)} "
            f"oracle={nonstandard} "
            f"config_sha256={_v31_inline_assembly_hash()}",
            flush=True,
        )

    return (
        train_ids,
        valid_ids,
        train_lookup,
        valid_lookup,
        nonstandard,
    )


def _v31_batch_flow_label(
    lookup,
    sample_id,
    reference,
):
    if torch.is_tensor(sample_id):
        ids = (
            sample_id.detach()
            .cpu()
            .tolist()
        )
    else:
        ids = list(sample_id)

    try:
        flow = torch.stack(
            [
                lookup[int(sid)]
                for sid in ids
            ],
            dim=0,
        )
    except KeyError as exc:
        raise RuntimeError(
            f"Flow label not found for sample_id={exc.args[0]}"
        ) from exc

    return flow.to(
        device=reference.device,
        dtype=torch.float32,
        non_blocking=True,
    )

def v35_ddim_segment(
    diffusion, x, timesteps, start_index, end_index,
    condition_y, condition_h, v_mask,
):
    """复用正式DDIM的eta=0更新；最后一步直接返回x0。"""
    total_steps = len(timesteps)
    was_training = bool(diffusion.training)
    if was_training:
        diffusion.eval()
    try:
        for step_index in range(start_index, end_index):
            x = diffusion._apply_sampling_mask(x, v_mask)
            t = torch.full(
                (x.size(0),), int(timesteps[step_index].item()),
                device=x.device, dtype=torch.long,
            )
            model_output = diffusion(
                residual_t=x, t=t, y_base=condition_y,
                x_hist=condition_h, prediction_type=prediction_type,
                return_corrector=False,
            )
            model_output = diffusion._apply_sampling_mask(model_output, v_mask)
            if step_index == total_steps - 1:
                x0_pred, _ = diffusion.predict_x0_eps_from_model_output(
                    model_output=model_output, x_t=x, t=t,
                    prediction_type=prediction_type,
                )
                x0_pred = diffusion._apply_sampling_mask(x0_pred, v_mask)
                x = diffusion.refine_x0(
                    x0_pred=x0_pred, t=t, y_base=condition_y,
                    x_hist=condition_h, sample_mask=v_mask,
                )
            else:
                t_next = torch.full(
                    (x.size(0),), int(timesteps[step_index + 1].item()),
                    device=x.device, dtype=torch.long,
                )
                x, _, _ = diffusion.ddim_deterministic_step_from_model_output(
                    x_t=x, t=t, t_next=t_next,
                    model_output=model_output, y_base=condition_y,
                    x_hist=condition_h, prediction_type=prediction_type,
                    sample_mask=v_mask,
                )
    finally:
        if was_training:
            diffusion.train()
    return diffusion._apply_sampling_mask(x, v_mask)


def V35_apply_ddim_ukt_gradient_cache(
    diffusion, y_base, x_hist, residual_norm, output_mask,
    residual_stats, h_diff_tensor, scaler, delta_flow_stats,
    diffusion_objective_weight,
):
    """完整DDIM采样：中心约束+超额幅度，逐成员缓存反传。"""
    if diffusion.corrector_enabled:
        raise RuntimeError(
            "DDIM UKT auxiliary gradient cache "
            "currently does not support Corrector"
        )

    v_mask = mask5_from_output_mask(output_mask, residual_norm).float()
    y_mask = mask5_from_output_mask(output_mask, y_base).float()
    h_mask = mask5_from_output_mask(output_mask, x_hist).float()
    condition_y = y_base.detach()
    condition_h = x_hist.detach()
    if mask_condition:
        condition_y = condition_y * y_mask
        condition_h = condition_h * h_mask

    timesteps = diffusion.build_ddim_timesteps(
        sample_steps=ddim_center_steps, target_device=residual_norm.device,
    )
    first_tail_index = ddim_center_steps - ddim_center_grad_steps
    state_cache = []
    flow_cache = []
    amp_enabled = use_amp and residual_norm.device.type == "cuda"

    # 第一遍：每个成员真正执行完整DDIM，无梯度图；仅存K2入口状态和12个Flow。
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=amp_enabled):
        for _ in range(ddim_center_members):
            x = torch.randn_like(residual_norm)
            if mask_noise:
                x = x * v_mask
            x = diffusion._apply_sampling_mask(x, v_mask)
            x = v35_ddim_segment(
                diffusion, x, timesteps, 0, first_tail_index,
                condition_y, condition_h, v_mask,
            )
            # M8的K2入口状态缓存在CPU，避免8个大张量长期驻留GPU。
            state_cache.append(x.detach().cpu())
            x_final = v35_ddim_segment(
                diffusion, x, timesteps, first_tail_index,
                ddim_center_steps, condition_y, condition_h, v_mask,
            )
            with torch.cuda.amp.autocast(enabled=False):
                delta_v_phys = denormalize_residual_norm(
                    residual_norm=x_final.float(), residual_stats=residual_stats,
                ) * v_mask
                flow = compute_ukt_from_v_phys(
                    delta_v_phys, h_diff_tensor,
                )
            flow_cache.append(flow.detach().float().div(1e6))
            del x, x_final, delta_v_phys, flow

    # [M,B,T]：完整DDIM的原生UKT订正，单位Sv，不做任何采样后修正。
    member_flow_sv = torch.stack(flow_cache, dim=0)
    center_sv = member_flow_sv.mean(dim=0)
    # 直接约束M个原生完整DDIM成员的实际集合中心，而不是旧版U-statistic。
    negative_center_sv = torch.clamp(center_sv, max=0.0)
    positive_excess_sv = torch.relu(
        center_sv - float(ddim_center_positive_tolerance_sv)
    )
    center_loss_raw = (
        float(ddim_center_negative_weight) * negative_center_sv.square()
        + positive_excess_sv.square()
    ).mean()

    # Loss对每个成员Flow的梯度完全相同：先对中心求导，再除以成员数。
    center_grad_sv = (
        2.0 * (
            float(ddim_center_negative_weight) * negative_center_sv
            + positive_excess_sv
        ) / float(center_sv.numel() * ddim_center_members)
    ) * float(lambda_ddim_center) * float(diffusion_objective_weight)

    center_upstream = center_grad_sv.unsqueeze(0).expand_as(member_flow_sv)

    amplitude_loss_raw = member_flow_sv.new_zeros(())
    amplitude_upstream = torch.zeros_like(member_flow_sv)
    amplitude_trigger_rate = member_flow_sv.new_zeros(())
    amplitude_threshold_sv = None
    amplitude_scale_sv = None

    if lambda_ddim_amplitude > 0.0:
        amplitude_threshold_sv = (
            delta_flow_stats["ddim_amplitude_q2d"].detach().to(
                device=member_flow_sv.device, dtype=member_flow_sv.dtype,
            ).unsqueeze(0).div(1e6)
        )

        amplitude_scale_sv = (
            delta_flow_stats["ddim_amplitude_s2d"].detach().to(
                device=member_flow_sv.device, dtype=member_flow_sv.dtype,
            ).unsqueeze(0).div(1e6)
        )

        # 超出Train参考分位数才惩罚：这是Loss的hinge，不是裁剪预测结果。
        exceed_sv = torch.relu(member_flow_sv.abs() - amplitude_threshold_sv)
        normalized_excess = exceed_sv / amplitude_scale_sv

        amplitude_loss_raw = normalized_excess.square().mean()

        amplitude_upstream = (
            2.0 * normalized_excess * member_flow_sv.sign()
            / amplitude_scale_sv
            / float(member_flow_sv.numel())
        ) * float(lambda_ddim_amplitude) * float(diffusion_objective_weight)

        amplitude_trigger_rate = (exceed_sv > 0.0).float().mean()

    # 两项Loss先在最终UKT Flow层合并，K2仅反向传播一次。
    flow_upstream = center_upstream + amplitude_upstream

    if (
        not torch.isfinite(center_loss_raw)
        or not torch.isfinite(amplitude_loss_raw)
        or not torch.isfinite(flow_upstream).all()
    ):
        raise RuntimeError("V35 DDIM UKT loss or upstream gradient is nonfinite")

    # 监控当前微调Direct真实残差相对固定初始Direct阈值的变化。
    current_true_correction_abs_m3s = member_flow_sv.new_zeros(())
    current_true_exceed_rate = member_flow_sv.new_zeros(())

    if lambda_ddim_amplitude > 0.0:
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            true_delta_v = denormalize_residual_norm(
                residual_norm=residual_norm.detach().float(),
                residual_stats=residual_stats,
            ) * v_mask

            true_delta_flow_sv = compute_ukt_from_v_phys(
                true_delta_v, h_diff_tensor,
            ).div(1e6)

            current_true_correction_abs_m3s = true_delta_flow_sv.abs().mean() * 1e6

            current_true_exceed_rate = (
                true_delta_flow_sv.abs() > amplitude_threshold_sv.squeeze(0)
            ).float().mean()



    trainable = [p for p in diffusion.parameters() if p.requires_grad]
    center_grad_accum = [torch.zeros_like(p) for p in trainable]
    amp_scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
    max_replay_error_sv = 0.0

    # 第二遍：每次只重建一个成员的K2计算图，立刻释放；不触碰Direct参数。
    for member_idx in range(ddim_center_members):
        with torch.enable_grad(), torch.cuda.amp.autocast(enabled=amp_enabled):
            x_final = v35_ddim_segment(
                diffusion, state_cache[member_idx].to(
                    device=residual_norm.device, non_blocking=False,
                ), timesteps,
                first_tail_index, ddim_center_steps,
                condition_y, condition_h, v_mask,
            )
            with torch.cuda.amp.autocast(enabled=False):
                delta_v_phys = denormalize_residual_norm(
                    residual_norm=x_final.float(), residual_stats=residual_stats,
                ) * v_mask
                flow_replay_sv = compute_ukt_from_v_phys(
                    delta_v_phys, h_diff_tensor,
                ).div(1e6)
        replay_error = float(
            (flow_replay_sv.detach() - member_flow_sv[member_idx])
            .abs().max().item()
        )
        max_replay_error_sv = max(max_replay_error_sv, replay_error)
        if replay_error > 1e-3:
            raise RuntimeError(
                "V35 K2 replay differs from no-grad DDIM by "
                f"{replay_error:.6e} Sv; check stochastic layers or sampling parity"
            )
        grads = torch.autograd.grad(
            outputs=flow_replay_sv,
            inputs=trainable,
            grad_outputs=flow_upstream[member_idx] * amp_scale,
            allow_unused=True,
        )
        for accumulated, gradient in zip(center_grad_accum, grads):
            if gradient is not None:
                accumulated.add_(gradient.detach())
        del x_final, delta_v_phys, flow_replay_sv, grads

    # 普通DDP backward已经完成；这里只手工同步新辅助项的梯度。
    # 两种梯度都处于同一AMP scale，稍后统一由原有scaler.unscale_处理。
    with torch.no_grad():
        grad_sq = torch.zeros((), device=residual_norm.device)
        for parameter, gradient in zip(trainable, center_grad_accum):
            if is_dist_avail_and_initialized():
                dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
                gradient.div_(float(world_size))
            grad_sq += gradient.float().square().sum()
            if parameter.grad is None:
                parameter.grad = gradient
            else:
                parameter.grad.add_(gradient)
        grad_norm = grad_sq.sqrt().div(amp_scale)

    return {
        "ddim_center_active": center_loss_raw.new_tensor(1.0),
        "ddim_center_loss_raw": center_loss_raw.detach(),
        "ddim_center_contrib": (
            center_loss_raw * lambda_ddim_center * diffusion_objective_weight
        ).detach(),
        "ddim_center_abs_m3s": (center_sv.abs().mean() * 1e6).detach(),
        "ddim_center_bias_m3s": (center_sv.mean() * 1e6).detach(),
        "ddim_center_negative_rate": (center_sv < 0).float().mean().detach(),
        "ddim_center_positive_rate": (center_sv > 0).float().mean().detach(),
        "ddim_center_negative_abs_m3s": (
            (-center_sv).clamp_min(0).mean() * 1e6
        ).detach(),
        "ddim_center_spread_m3s": (
            member_flow_sv.var(dim=0, unbiased=True).mean().sqrt() * 1e6
        ).detach(),
        "ddim_center_lead_m3s": (center_sv.mean(dim=0) * 1e6).detach(),
        "ddim_center_member_rms_m3s": (
            member_flow_sv.square().mean().sqrt() * 1e6
        ).detach(),

        "ddim_amplitude_loss_raw": amplitude_loss_raw.detach(),
        "ddim_amplitude_contrib": (
            amplitude_loss_raw * lambda_ddim_amplitude * diffusion_objective_weight
        ).detach(),
        "ddim_amplitude_abs_mean_m3s": (member_flow_sv.abs().mean() * 1e6).detach(),
        "ddim_amplitude_abs_max_m3s": (member_flow_sv.abs().max() * 1e6).detach(),
        "ddim_amplitude_trigger_rate": amplitude_trigger_rate.detach(),

        "ddim_amplitude_trigger_lead": (
            (member_flow_sv.abs() > amplitude_threshold_sv).float().mean(dim=(0, 1))
            if amplitude_threshold_sv is not None
            else member_flow_sv.new_zeros(output_len)
        ).detach(),

        "ddim_amplitude_flow_grad_norm": amplitude_upstream.norm().detach(),
        "ddim_center_flow_grad_norm": center_upstream.norm().detach(),
        "ddim_amplitude_current_true_abs_m3s": current_true_correction_abs_m3s.detach(),
        "ddim_amplitude_current_true_exceed_rate": current_true_exceed_rate.detach(),

        "ddim_center_grad_norm": grad_norm.detach(),
        "ddim_center_replay_max_diff_sv": center_loss_raw.new_tensor(max_replay_error_sv),
    }

@torch.no_grad()
def v32_distribution_metrics(residual_norm, output_mask):
    """使用固定统计量监控在线V残差标准化分布。"""
    mask = mask5_from_output_mask(output_mask, residual_norm).float()
    weight = mask.expand_as(residual_norm)
    values = residual_norm.detach().float()
    count = weight.sum().clamp_min(1.0)
    mean = (values * weight).sum() / count
    std = ((values - mean).square() * weight).sum().div(count).sqrt()
    return {
        "v32_v_residual_z_mean": mean.detach(),
        "v32_v_residual_z_std": std.detach(),
        "v32_v_residual_z_abs": (
            (values.abs() * weight).sum().div(count).detach()
        ),
    }


def v32_audit_rnn2_gradients(
    model_ref, train_dataset, residual_stats, max_min_list,
    output_mask, delta_flow_stats, h_diff_tensor, epoch,
):
    """低频独立审计；只计算rnn2参数梯度，不更新权重。"""
    if joint_grad_mode not in ("standard", "weak", "isolated"):
        raise ValueError(joint_grad_mode)
    x_hist, y_true, _, _ = train_dataset[0]
    x_hist = x_hist.unsqueeze(0).to(device=device, dtype=torch.float32)
    y_true = y_true.unsqueeze(0).to(device=device, dtype=torch.float32)
    params = [p for p in model_ref.old_ukt.rnn2.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable rnn2 parameters")
    selected_count = min(joint_gradient_audit_param_tensors, len(params))
    indexes = np.linspace(0, len(params)-1, selected_count).round().astype(int)
    selected = [params[int(i)] for i in indexes]
    cuda_devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(experiment_seed + 99001)
        with torch.enable_grad():
            with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                _, metrics, _, _ = model_ref(
                    x_hist=x_hist, y_true=y_true,
                    residual_stats=residual_stats,
                    max_min_list=max_min_list, output_mask=output_mask,
                    delta_flow_stats=delta_flow_stats,
                    h_diff_tensor=h_diff_tensor,
                    compute_full_metrics=False,
                    current_epoch=epoch,
                    return_audit_components=True,
                )
            g_old = torch.autograd.grad(
                metrics["_audit_old_loss_graph"],
                selected,
                retain_graph=True,
                allow_unused=True,
            )

            g_flow = torch.autograd.grad(
                metrics["_audit_old_flow_loss_graph"],
                selected,
                retain_graph=True,
                allow_unused=True,
            )

            if lambda_old_v12 > 0:
                g_v12 = torch.autograd.grad(
                    metrics["_audit_old_v12_loss_graph"],
                    selected,
                    retain_graph=True,
                    allow_unused=True,
                )
            else:
                g_v12 = [None] * len(selected)

            g_diff = torch.autograd.grad(
                metrics["_audit_diff_loss_graph"],
                selected,
                allow_unused=True,
            )
    with torch.no_grad():
        old_sq = torch.zeros((), device=device, dtype=torch.float64)
        diff_sq = torch.zeros_like(old_sq)
        inner = torch.zeros_like(old_sq)
        for ga, gb in zip(g_old, g_diff):
            if ga is not None:
                old_sq += ga.detach().double().square().sum()
            if gb is not None:
                diff_sq += gb.detach().double().square().sum()
            if ga is not None and gb is not None:
                inner += (ga.detach().double() * gb.detach().double()).sum()
        old_norm = float(old_sq.sqrt().item())

        v12_grad_sq = sum(
            (
                grad.detach().double().square().sum()
                for grad in g_v12
                if grad is not None
            ),
            torch.zeros(
                (),
                dtype=torch.float64,
                device=device,
            ),
        )

        v12_norm = float(
            v12_grad_sq.sqrt().item()
        )

        flow_grad_sq = sum(
            (
                grad.detach().double().square().sum()
                for grad in g_flow
                if grad is not None
            ),
            torch.zeros(
                (),
                dtype=torch.float64,
                device=device,
            ),
        )
        flow_norm = float(flow_grad_sq.sqrt().item())

        diff_norm = float(diff_sq.sqrt().item())
        cosine = float(
            (inner / (old_sq * diff_sq).sqrt().clamp_min(1e-24)).item()
        )

        print(
            "[V34_direct_gradient_balance] "
            f"epoch={epoch} mode={joint_grad_mode} "
            f"sampled_tensors={len(selected)} "
            f"Flow_weighted_grad={flow_norm:.6e} "
            f"V12_weighted_grad={v12_norm:.6e} "
            f"V12_to_Flow_grad_ratio="
            f"{v12_norm / max(flow_norm, 1e-12):.6f} "
            f"Direct_total_grad={old_norm:.6e} "
            f"Diff_grad={diff_norm:.6e} "
            f"Diff_to_Direct_grad_ratio="
            f"{diff_norm / max(old_norm, 1e-12):.6e} "
            f"Diff_Direct_cosine={cosine:.5f}",
            flush=True,
        )


class V32JointTrainModel(torch.nn.Module):
    """统一DDP包装的UKT+Diffusion联合训练前向。"""

    def __init__(self, old_ukt, diffusion):
        super().__init__()
        self.old_ukt = old_ukt
        self.diffusion = diffusion

    def forward(
        self, x_hist, y_true, residual_stats, max_min_list,
        output_mask, delta_flow_stats, h_diff_tensor,
        compute_full_metrics, current_epoch,
        return_audit_components=False, current_batch_index=0,
    ):
        # 统一DDP前向：Direct独立监督；Diffusion允许极弱y_base条件梯度。
        with torch.cuda.amp.autocast(
            enabled=(old_ukt_use_amp and x_hist.device.type == "cuda")
        ):
            pred_all, y_base, h_base = self.old_ukt.forecast_joint_all(
                x_hist, history_len=input_len, forecast_len=output_len,
            )
            old_labels = torch.cat((x_hist[:, 1:], y_true), dim=1)

        # Flow积分和SmoothL1统一使用FP32，不受外层扩散AMP影响。
        with torch.cuda.amp.autocast(enabled=False):
            old_flow = compute_old_ukt_flow12_loss(
                y_base=y_base,
                y_true=y_true,
                max_min_list=max_min_list,
                output_mask=output_mask,
                h_diff_tensor=h_diff_tensor,
                lead_weights=old_ukt_flow_lead_weights,
            )

        old_v12_raw = masked_old_v12_mse(
            y_base,
            y_true,
            output_mask,
        )

        old_v12_scaled = (
            old_v12_raw / old_v12_reference_scale
        )

        old_loss = (
            lambda_old_flow12 * old_flow["loss"]
            + lambda_old_v12 * old_v12_scaled
        )
        if torch.is_grad_enabled() and (
            not y_base.requires_grad or not old_loss.requires_grad
        ):
            raise RuntimeError(
                "Old UKT Flow12 + V12 loss detached from rnn2"
            )

        # 旧V23-MSE仅作诊断，不参与反向传播。
        with torch.no_grad():
            old_v23_mse_diag = F.mse_loss(
                pred_all[:, :, 39:78].detach().float(),
                old_labels[:, :, 39:78].float(),
            )

        # V32的真实残差与q-state只充当监督，不反传到旧UKT。
        online_fields = build_online_residual_target(
            y_true=y_true,
            y_base=y_base.detach(),
            max_min_list=max_min_list,
            residual_stats=residual_stats,
        )
        residual_norm = online_fields["residual_norm"].detach()

        # 真实残差监督仍然detach，不经目标路径反馈Direct。
        # standard与weak均允许V-denoise Loss沿y_base条件路径回传rnn2。
        # isolated模式保持条件梯度隔离。
        condition_y = (
            y_base
            if joint_grad_mode in ("standard", "weak")
            else y_base.detach()
        )

        # V35继续只使用V去噪主Loss；完整DDIM中心梯度在普通DDP backward后独立累计。
        diffusion_loss, metrics = compute_field_residual_diffusion_loss(
            model=self.diffusion,
            y_base=condition_y,
            x_hist=x_hist.detach(),
            residual_norm=residual_norm,
            output_mask=output_mask,
            residual_stats=residual_stats,
            delta_flow_stats=delta_flow_stats,
            delta_flow_true_target=None,
            max_min_list=max_min_list,
            h_diff_tensor=h_diff_tensor,
            compute_full_metrics=compute_full_metrics,
            current_epoch=current_epoch,
        )
        # S2: DiffCast式加权联合基础Loss。
        # Direct内部Flow12/V12权重保持不变。
        # Diffusion内部V-denoise定义保持不变。
        # DDIM Center/Amplitude仍在train loop通过Gradient Cache累计。
        total_loss = (
            (1.0 - joint_alpha) * old_loss
            + joint_alpha * diffusion_loss
        )

        for key in (
            "ddim_center_active", "ddim_center_loss_raw", "ddim_center_contrib",
            "ddim_center_abs_m3s", "ddim_center_bias_m3s",
            "ddim_center_negative_rate", "ddim_center_positive_rate",
            "ddim_center_negative_abs_m3s", "ddim_center_spread_m3s",
            "ddim_center_member_rms_m3s", "ddim_center_grad_norm",
            "ddim_center_to_vden_grad_ratio", "ddim_center_replay_max_diff_sv",
            "ddim_amplitude_loss_raw", "ddim_amplitude_contrib",
            "ddim_amplitude_abs_mean_m3s", "ddim_amplitude_abs_max_m3s",
            "ddim_amplitude_trigger_rate", "ddim_amplitude_flow_grad_norm",
            "ddim_center_flow_grad_norm", "ddim_amplitude_current_true_abs_m3s",
            "ddim_amplitude_current_true_exceed_rate",
        ):
            metrics[key] = total_loss.new_zeros(())

        metrics["ddim_center_lead_m3s"] = y_base.new_zeros(output_len)
        metrics["ddim_amplitude_trigger_lead"] = y_base.new_zeros(output_len)

        metrics["loss"] = total_loss.detach()
        metrics["joint_direct_loss"] = old_loss.detach()
        metrics["joint_diffusion_loss"] = diffusion_loss.detach()
        metrics["joint_alpha"] = total_loss.new_tensor(joint_alpha)

        metrics["old_ukt_mse"] = old_v23_mse_diag.detach()
        metrics["old_ukt_v12_mse"] = old_v12_raw.detach()
        metrics["old_ukt_v12_scaled"] = old_v12_scaled.detach()
        metrics["old_ukt_v12_contrib"] = (
            lambda_old_v12 * old_v12_scaled
        ).detach()
        metrics["old_ukt_flow_loss"] = old_flow["loss"].detach()
        metrics["old_ukt_flow_contrib"] = (
            lambda_old_flow12 * old_flow["loss"]
        ).detach()
        metrics["old_ukt_flow_mae"] = old_flow["mae_m3s"]
        metrics["old_ukt_flow_bias"] = old_flow["bias_m3s"]
        metrics["old_ukt_flow_mae_lead"] = old_flow["mae_lead_m3s"]
        metrics["diffusion_loss"] = diffusion_loss.detach()
        if compute_full_metrics:
            with torch.no_grad():
                metrics["old_ukt_full_mse_diag"] = F.mse_loss(
                    pred_all.detach().float(), old_labels.float(),
                )
                for name, start, end in (
                    ("u", 0, 39), ("temp", 78, 117),
                    ("salt", 117, 156), ("ssh", 156, 157),
                ):
                    metrics[f"old_ukt_{name}_mse_diag"] = F.mse_loss(
                        pred_all[:, :, start:end].detach().float(),
                        old_labels[:, :, start:end].float(),
                    )
            metrics.update(v32_distribution_metrics(
                residual_norm, output_mask,
            ))
        # 不序列化训练图；仅供本Batch真实梯度比例限幅与低频审计。
        if return_audit_components or joint_grad_mode == "weak":
            metrics["_audit_old_loss_graph"] = old_loss
            metrics["_audit_old_flow_loss_graph"] = (
                lambda_old_flow12 * old_flow["loss"]
            )
            metrics["_audit_old_v12_loss_graph"] = (
                lambda_old_v12 * old_v12_scaled
            )
            metrics["_audit_diff_loss_graph"] = diffusion_loss

        return total_loss, metrics, y_base.detach(), residual_norm


def capture_direct_gradients(old_loss, old_ukt):
    """用本地old_loss计算参数梯度，并手动跨DDP同步供精确限幅。"""
    params = [p for p in old_ukt.rnn2.parameters() if p.requires_grad]
    grads = torch.autograd.grad(
        old_loss, params, retain_graph=True, allow_unused=True,
    )
    copied = [
        (g.detach().float().clone() if g is not None else torch.zeros_like(p))
        for p, g in zip(params, grads)
    ]
    if is_dist_avail_and_initialized():
        for g in copied:
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g.div_(float(world_size))
    return params, copied


def apply_weak_feedback_gradient_cap(params, direct_grads, max_ratio, clip_value):
    """按Direct独立训练的裁剪后梯度，限制实际加入rnn2的扩散反馈。"""
    clip_value = float(clip_value)
    if clip_value <= 0:
        raise ValueError("clip_value must be positive")

    sq_direct = torch.zeros((), device=device, dtype=torch.float64)
    sq_feedback = torch.zeros_like(sq_direct)
    inner = torch.zeros_like(sq_direct)
    clipped_direct_grads = []
    raw_feedback_grads = []

    for p, base in zip(params, direct_grads):
        base = base.float()
        full = p.grad.detach().float() if p.grad is not None else torch.zeros_like(base)
        extra = full - base
        base_clipped = base.clamp(-clip_value, clip_value)
        clipped_direct_grads.append(base_clipped)
        raw_feedback_grads.append(extra)

        a = base_clipped.double()
        b = extra.double()
        sq_direct += a.square().sum()
        sq_feedback += b.square().sum()
        inner += (a * b).sum()

    old_norm = float(sq_direct.sqrt().item())
    diff_norm = float(sq_feedback.sqrt().item())

    scale = (
        min(1.0, float(max_ratio) * old_norm / diff_norm)
        if old_norm > 0.0 and diff_norm > 0.0 else 0.0
    )

    sq_applied = torch.zeros_like(sq_direct)

    for p, base_clipped, extra in zip(
        params, clipped_direct_grads, raw_feedback_grads
    ):
        final_grad = (base_clipped + scale * extra).clamp(
            -clip_value, clip_value
        )

        sq_applied += (
            final_grad.double() - base_clipped.double()
        ).square().sum()

        if p.grad is None:
            p.grad = final_grad.to(dtype=p.dtype)
        else:
            p.grad.copy_(final_grad.to(dtype=p.grad.dtype))

    applied_norm = float(sq_applied.sqrt().item())
    cosine = float(
        (inner / (sq_direct * sq_feedback).sqrt().clamp_min(1e-24)).item()
    )

    return {
        "weak_old_grad_norm": old_norm,
        "weak_diff_grad_norm_raw": diff_norm,
        "weak_diff_grad_norm_applied": applied_norm,
        "weak_feedback_raw_ratio": diff_norm / max(old_norm, 1e-12),
        "weak_feedback_applied_ratio": applied_norm / max(old_norm, 1e-12),
        "weak_feedback_scale": scale,
        "weak_feedback_cosine": cosine,
    }


def train_test(
    net,
    old_ukt,
    epoch_num_local,
    batch_size_local,
    residual_stats,
    max_min_list,
    h_diff_tensor,
    map_tensor,
    output_mask,
):
    split_config = get_data_splits()

    train_dataset = RFV1FieldResidualDataset(
        sample_ids=split_config[
            "train_sample_ids"
        ],
        x_hist_frames_path=(
            x_hist_frames_path
        ),
        x_hist_frames_start_idx=(
            x_hist_frames_start_idx
        ),
        input_len=input_len,
        output_len=output_len,
    )

    valid_dataset = RFV1FieldResidualDataset(
        sample_ids=split_config[
            "valid_sample_ids"
        ],
        x_hist_frames_path=(
            x_hist_frames_path
        ),
        x_hist_frames_start_idx=(
            x_hist_frames_start_idx
        ),
        input_len=input_len,
        output_len=output_len,
    )

    # V32: 完全保留正常Train/Valid样本与同ID的未来真值。
    # Flow监督已关闭，不加载任何Flow缓存，也不读取Test标签。
    # 以下占位均仅支持既有Flow诊断代码执行，绝不进入Loss。
    assert float(lambda_flow) == 0.0
    assert float(lambda_v_structure) == 0.0
    flow_zeros = torch.zeros(1, output_len, device=device)
    flow_ones = torch.ones(1, output_len, device=device)
    delta_flow_stats = {
        "mean_2d": flow_zeros,
        "std_2d": flow_ones,
        "mean_1d": flow_zeros.view(output_len),
        "std_1d": flow_ones.view(output_len),
        "sample_count": len(train_dataset),
        "definition": "V32_diagnostic_only_no_flow_supervision",
    }

    if lambda_energy > 0.0 or lambda_ddim_amplitude > 0.0:
        if not initial_direct_flow_cache_dir:
            raise ValueError(
                "UKT amplitude statistics require "
                "--initial_direct_flow_cache_dir"
            )

        cache = _load_initial_direct_flow_cache(
            "train", train_dataset.sample_ids, max_min_list,
            h_diff_tensor, output_mask,
        )

        train_delta = torch.as_tensor(
            cache["flow_true"] - cache["flow_direct_initial"],
            dtype=torch.float32, device=device,
        )

        train_scale = train_delta.std(
            dim=0,
            unbiased=False,
        ).clamp_min(1.0)

        if lambda_energy > 0.0:
            quantile = torch.quantile(
                train_delta.abs(),
                energy_quantile,
                dim=0,
            )

            delta_flow_stats["energy_q2d"] = quantile.view(
                1, output_len,
            )

            delta_flow_stats["energy_s2d"] = train_scale.view(
                1, output_len,
            )

        if lambda_ddim_amplitude > 0.0:
            amplitude_quantile = torch.quantile(
                train_delta.abs(),
                ddim_amplitude_quantile,
                dim=0,
            )

            delta_flow_stats["ddim_amplitude_q2d"] = (
                amplitude_quantile.view(1, output_len)
            )

            delta_flow_stats["ddim_amplitude_s2d"] = (
                train_scale.view(1, output_len)
            )

            if is_main_process():
                print(
                    "[V35_ddim_amplitude_reference] "
                    f"quantile={ddim_amplitude_quantile:.3f} "
                    f"threshold_lead_m3s="
                    f"{amplitude_quantile.detach().cpu().tolist()} "
                    f"scale_lead_m3s="
                    f"{train_scale.detach().cpu().tolist()} "
                    "source=Train2021_initial_Direct",
                    flush=True,
                )

    if distributed:
        dist.barrier()

    valid_t_lookup = (
        build_fixed_validation_t_lookup(
            valid_sample_ids=(
                valid_dataset.sample_ids
            ),
            timesteps=diffusion_steps,
            seed=valid_t_seed,
        )
    )



    if distributed:
        if (
            train_sampler_mode
            == "block_shuffle_distributed"
        ):
            train_sampler = (
                BlockShuffleDistributedSampler(
                    dataset=train_dataset,
                    num_replicas=world_size,
                    rank=rank,
                    block_size=train_block_size,
                    batch_size=batch_size_local,
                    shuffle=True,
                    seed=train_sampler_seed,
                )
            )
        elif train_sampler_mode == "random_distributed":
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=train_sampler_seed,
                drop_last=False,
            )
        else:
            raise ValueError(
                "unsupported train_sampler_mode: "
                f"{train_sampler_mode}"
            )

        valid_sampler = (
            NoPaddingDistributedEvalSampler(
                dataset=valid_dataset,
                num_replicas=world_size,
                rank=rank,
            )
        )
    else:
        train_sampler = None
        valid_sampler = None

    train_loader_kwargs = {
        "dataset": train_dataset,
        "sampler": train_sampler,
        "shuffle": (
            train_sampler is None
        ),
        "batch_size": batch_size_local,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": (
            num_workers > 0
        ),
        "drop_last": True,
    }

    if num_workers > 0:
        train_loader_kwargs[
            "prefetch_factor"
        ] = 1

    train_loader = DataLoader(
        **train_loader_kwargs
    )

    valid_loader_kwargs = {
        "dataset": valid_dataset,
        "sampler": valid_sampler,
        "shuffle": False,
        "batch_size": batch_size_local,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": (
            num_workers > 0
        ),
        "drop_last": False,
    }

    if num_workers > 0:
        valid_loader_kwargs[
            "prefetch_factor"
        ] = 1

    valid_loader = DataLoader(
        **valid_loader_kwargs
    )

    global old_v12_reference_scale
    if lambda_old_v12 <= 0.0:
        old_v12_reference_scale = 1.0
        old_v12_reference_source = "disabled_v12_loss"
    elif old_v12_reference_override > 0.0:
        old_v12_reference_scale = old_v12_reference_override
        old_v12_reference_source = "command_override_skip_train_scan"
    else:
        old_v12_reference_scale = initial_old_v12_reference(
            old_ukt, train_dataset, output_mask, batch_size_local,
        )
        old_v12_reference_source = "full_train2021_scan"

    if is_main_process():
        print(
            "[old_v12_reference] "
            f"train_initial_v12_mse={old_v12_reference_scale:.8e} "
            f"source={old_v12_reference_source}",
            flush=True,
        )

    selftest_loader = None
    selftest_sample_ids = []
    selftest_initial_direct_cache = None
    valid_initial_direct_cache = None

    if not initial_direct_flow_cache_dir:
        raise ValueError(
            f"{MODEL_VERSION} training requires --initial_direct_flow_cache_dir "
            "for original Direct comparison"
        )

    if is_main_process():
        valid_initial_direct_cache = _load_initial_direct_flow_cache(
            "valid", valid_dataset.sample_ids,
            max_min_list, h_diff_tensor, output_mask,
        )

    if enable_epoch_selftest:
        if selftest_split == "train":
            selftest_source_sample_ids = train_dataset.sample_ids
        elif selftest_split == "valid":
            selftest_source_sample_ids = valid_dataset.sample_ids
        else:
            selftest_source_sample_ids = split_config["test_sample_ids"]

        if is_main_process():
            selftest_initial_direct_cache = _load_initial_direct_flow_cache(
                selftest_split, selftest_source_sample_ids,
                max_min_list, h_diff_tensor, output_mask,
            )

        selftest_sample_ids = (
            build_fixed_selftest_sample_ids(
                source_sample_ids=selftest_source_sample_ids,
                requested_count=selftest_num_samples,
            )
        )

        selftest_dataset = (
            RFV1FieldResidualDataset(
                sample_ids=(
                    selftest_sample_ids
                ),
                x_hist_frames_path=(
                    x_hist_frames_path
                ),
                x_hist_frames_start_idx=(
                    x_hist_frames_start_idx
                ),
                input_len=input_len,
                output_len=output_len,
            )
        )

        selftest_loader = DataLoader(
            selftest_dataset,
            shuffle=False,
            batch_size=(
                selftest_batch_size
            ),
            num_workers=0,
            pin_memory=True,
            drop_last=False,
        )

    if is_main_process():
        print(
            "[data] "
            f"data_num={split_config['data_num']} "
            f"train_raw={split_config['train_raw_range']} "
            f"valid_raw={split_config['valid_raw_range']} "
            f"train_samples={len(train_dataset)} "
            f"valid_samples={len(valid_dataset)} "
            f"train_id_minmax={train_dataset.sample_ids[0]}/{train_dataset.sample_ids[-1]} "
            f"valid_id_minmax={valid_dataset.sample_ids[0]}/{valid_dataset.sample_ids[-1]} "
            f"train_batch_size/rank={batch_size_local} "
            f"world_size={world_size} "
            f"effective_train_batch={batch_size_local * world_size} "
            f"fixed_valid={fixed_valid_diffusion} "
            f"valid_t_seed={valid_t_seed} "
            f"valid_noise_seed={valid_noise_seed}",
            flush=True,
        )

        if enable_epoch_selftest:
            print(
                "[selftest_data] "
                f"split={selftest_split} "
                f"num_samples="
                f"{len(selftest_sample_ids)} "
                f"batch_size="
                f"{selftest_batch_size} "
                f"num_members="
                f"{selftest_num_members} "
                f"sample_steps="
                f"{selftest_sample_steps} "
                f"sample_ids="
                f"{selftest_sample_ids}",
                flush=True,
            )

    if is_main_process() and distributed:
        if (
            train_sampler_mode
            == "block_shuffle_distributed"
        ):
            print(
                "[train_sampler] "
                "mode=block_shuffle_distributed "
                f"block_size={train_sampler.block_size} "
                f"seed={train_sampler.seed} "
                f"original_samples={len(train_dataset)} "
                f"num_blocks={train_sampler.num_blocks} "
                f"blocks_per_rank="
                f"{train_sampler.blocks_per_rank} "
                f"samples_per_rank="
                f"{train_sampler.num_samples} "
                f"global_sampler_size="
                f"{train_sampler.total_size} "
                f"padding_samples="
                f"{train_sampler.total_size - len(train_dataset)} "
                f"batches_per_rank="
                f"{train_sampler.num_samples // batch_size_local} "
                "padding_policy=local_block_repeat",
                flush=True,
            )
        elif train_sampler_mode == "random_distributed":
            print(
                "[train_sampler] "
                "mode=random_distributed "
                f"seed={train_sampler.seed} "
                f"shuffle={train_sampler.shuffle} "
                f"original_samples={len(train_dataset)} "
                f"samples_per_rank="
                f"{train_sampler.num_samples} "
                f"global_sampler_size="
                f"{train_sampler.total_size} "
                f"padding_samples="
                f"{train_sampler.total_size - len(train_dataset)} "
                f"batches_per_rank="
                f"{train_sampler.num_samples // batch_size_local} "
                "padding_policy=distributed_sampler_default",
                flush=True,
            )

    model_ref = net.module if hasattr(net, "module") else net
    diffusion_ref = model_ref.diffusion
    old_ukt = model_ref.old_ukt

    optimizer = torch.optim.AdamW(
        (p for p in diffusion_ref.parameters() if p.requires_grad),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=weight_decay,
    )

    old_ukt_optimizer = torch.optim.Adam(
        (p for p in old_ukt.rnn2.parameters() if p.requires_grad),
        lr=old_ukt_lr,
    )

    old_ukt_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        old_ukt_optimizer,
        factor=0.5,
        patience=4,
    )

    if lr_scheduler == "multistep":
        scheduler = (
            torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=list(
                    lr_milestones
                ),
                gamma=lr_gamma,
            )
        )
    elif lr_scheduler == "none":
        scheduler = None
    else:
        raise ValueError(
            "unsupported lr_scheduler: "
            f"{lr_scheduler}"
        )

    scaler = torch.cuda.amp.GradScaler(
        enabled=(
            use_amp
            and device.type == "cuda"
        )
    )

    ema = (
        ModelEMA(model=diffusion_ref, decay=ema_decay)
        if is_main_process() else None
    )

    best_valid_loss = float("inf")
    best_valid_v_score = float("inf")
    best_valid_flow_score = float("inf")

    # V14:
    # 小规模sampling selftest只做sanity check，
    # 不参与early-stop，也不产生“best sampling” checkpoint。
    # 最终sampling checkpoint由训练结束后完整123个valid样本
    # 的离线小集合评估选择。
    start_epoch = 1
    done_epoch = 0

    if resume:
        ckpt = torch_load_full_checkpoint(
            resume_ckpt,
            map_location="cpu",
        )

        if "old_ukt_state_dict" not in ckpt:
            raise RuntimeError("V32联合训练不能直接resume旧V31：必须使用V32的latest.pt")
        check_resume_config_compatibility(ckpt)
        resume_model_state = ckpt.get(
            "raw_model_state_dict",
            ckpt.get(
                "model_state_dict",
                None,
            ),
        )

        if resume_model_state is None:
            raise KeyError(
                "resume checkpoint missing both "
                "raw_model_state_dict and model_state_dict: "
                f"{resume_ckpt}"
            )

        diffusion_ref.load_state_dict(
            resume_model_state,
            strict=resume_strict_load,
        )
        if "old_ukt_state_dict" not in ckpt:
            raise KeyError("V33 resume requires old_ukt_state_dict")

        old_ukt.load_state_dict(
            ckpt["old_ukt_state_dict"],
            strict=True,
        )

        if lambda_old_v12 > 0.0:
            saved_v12_scale = ckpt.get(
                "old_v12_reference_scale",
                None,
            )

            if saved_v12_scale is None:
                raise RuntimeError(
                    "V33 resume checkpoint missing "
                    "old_v12_reference_scale"
                )

            saved_v12_scale = float(saved_v12_scale)

            if (
                not np.isfinite(saved_v12_scale)
                or saved_v12_scale <= 0.0
            ):
                raise RuntimeError(
                    "Invalid saved old_v12_reference_scale: "
                    f"{saved_v12_scale}"
                )

            if not np.isclose(
                old_v12_reference_scale,
                saved_v12_scale,
                rtol=1e-5,
                atol=1e-9,
            ):
                raise RuntimeError(
                    "V12 reference scale mismatch on resume: "
                    f"recomputed={old_v12_reference_scale:.8e}, "
                    f"checkpoint={saved_v12_scale:.8e}"
                )

            old_v12_reference_scale = saved_v12_scale

        if is_main_process():
            if "ema_model_state_dict" in ckpt:
                ema.load_model_state_dict(
                    ckpt["ema_model_state_dict"],
                    num_updates=ckpt.get(
                        "ema_num_updates",
                        0,
                    ),
                )
            else:
                ema.copy_from_model(
                    diffusion_ref
                )
                ema.num_updates = 0

                print(
                    "[resume] checkpoint has no "
                    "ema_model_state_dict; "
                    "EMA is initialized from resumed raw weights.",
                    flush=True,
                )

        if resume_load_optimizer:
            if "optimizer_state_dict" not in ckpt:
                raise KeyError(
                    f"--resume_load_optimizer true but checkpoint has no optimizer_state_dict: {resume_ckpt}"
                )
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            move_optimizer_state_to_device(optimizer, device)
            if "old_ukt_optimizer_state_dict" not in ckpt:
                raise KeyError("V32 resume requires old_ukt_optimizer_state_dict")
            old_ukt_optimizer.load_state_dict(ckpt["old_ukt_optimizer_state_dict"])
            move_optimizer_state_to_device(old_ukt_optimizer, device)

        if (
            scheduler is not None
            and resume_load_scheduler
        ):
            if "scheduler_state_dict" not in ckpt:
                raise KeyError(
                    "--resume_load_scheduler true but "
                    "checkpoint has no scheduler_state_dict: "
                    f"{resume_ckpt}"
                )

            scheduler.load_state_dict(
                ckpt["scheduler_state_dict"]
            )
        if resume_load_scheduler:
            if "old_ukt_scheduler_state_dict" not in ckpt:
                raise KeyError("V32 resume requires old_ukt_scheduler_state_dict")
            old_ukt_scheduler.load_state_dict(ckpt["old_ukt_scheduler_state_dict"])

        if resume_load_scaler:
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            elif is_main_process():
                print("[resume] checkpoint has no scaler_state_dict; GradScaler starts fresh.", flush=True)

        if resume_restore_rng:
            restore_rng_state_from_checkpoint(ckpt)

        done_epoch = int(ckpt.get("epoch", 0))
        start_epoch = done_epoch + 1

        if "best_valid_total_loss" in ckpt:
            best_valid_loss = float(
                ckpt["best_valid_total_loss"]
            )
        elif "best_valid_loss" in ckpt:
            best_valid_loss = float(
                ckpt["best_valid_loss"]
            )
        elif "avg_valid_loss" in ckpt:
            best_valid_loss = float(
                ckpt["avg_valid_loss"]
            )
        else:
            best_valid_loss = float("inf")

        if "best_valid_v_score" in ckpt:
            best_valid_v_score = float(
                ckpt["best_valid_v_score"]
            )
        elif "avg_valid_v_mae" in ckpt:
            best_valid_v_score = float(
                ckpt["avg_valid_v_mae"]
            )
        else:
            best_valid_v_score = float("inf")

        if "best_valid_flow_score" in ckpt:
            best_valid_flow_score = float(
                ckpt["best_valid_flow_score"]
            )
        elif "avg_valid_flow_mae" in ckpt:
            best_valid_flow_score = float(
                ckpt["avg_valid_flow_mae"]
            )
        else:
            best_valid_flow_score = float("inf")


        if resume_extra_epochs > 0:
            epoch_num_local = done_epoch + int(resume_extra_epochs)

        if int(epoch_num_local) < int(start_epoch):
            if is_main_process():
                print(
                    "[resume] nothing to train: "
                    f"done_epoch={done_epoch}, start_epoch={start_epoch}, epoch_num_local={epoch_num_local}",
                    flush=True,
                )
            return

        if is_main_process():
            print("========== Resume training ==========")
            print(f"resume_ckpt          : {resume_ckpt}")
            print(f"resume_save_path     : {save_path}")
            print(f"done_epoch           : {done_epoch}")
            print(f"start_epoch          : {start_epoch}")
            print(f"target_total_epoch   : {epoch_num_local}")
            print(f"resume_extra_epochs  : {resume_extra_epochs}")
            print(
                f"best_valid_total     : "
                f"{best_valid_loss:.6e}"
            )
            print(
                f"best_valid_v         : "
                f"{best_valid_v_score:.6e}"
            )
            print(
                f"best_valid_flow      : "
                f"{best_valid_flow_score:.6e}"
            )
            print(f"load_optimizer       : {resume_load_optimizer}")
            print(f"load_scaler          : {resume_load_scaler}")
            print(f"load_scheduler       : {resume_load_scheduler}")

            print(f"restore_rng          : {resume_restore_rng}")
            print(f"check_config         : {resume_check_config}")
            print("=====================================", flush=True)



    for cur_epoch in range(int(start_epoch), int(epoch_num_local) + 1):
        epoch = cur_epoch - 1

        training_stage = (
            "p2_vden_transport_aux_standard_q_state"
        )

        current_flow_epoch_weight = float(
            build_flow_epoch_weight(
                current_epoch=cur_epoch,
                start_epoch=(
                    flow_epoch_anneal_start_epoch
                ),
                end_epoch=(
                    flow_epoch_anneal_end_epoch
                ),
                min_weight=(
                    flow_epoch_min_weight
                ),
                ref_tensor=torch.zeros(
                    (),
                    device=device,
                    dtype=torch.float32,
                ),
            ).item()
        )

        if is_main_process():
            print(
                "[training_stage] "
                f"epoch={cur_epoch} "
                f"stage={training_stage} "
                f"p2_gamma/k="
                f"{p2_gamma:.4f}/{p2_k:.4f} "
                f"flow_t_start/end/floor="
                f"{flow_high_noise_start_t}/"
                f"{flow_high_noise_end_t}/"
                f"{flow_high_noise_min_weight:.3f} "
                f"flow_epoch_start/end/min/current="
                f"{flow_epoch_anneal_start_epoch}/"
                f"{flow_epoch_anneal_end_epoch}/"
                f"{flow_epoch_min_weight:.3f}/"
                f"{current_flow_epoch_weight:.3f} "
                f"flow_lead_weights="
                f"{flow_lead_weights} "
                f"flow_lead_weights="
                f"{flow_lead_weights} "
                "trajectory_exposure=removed "
                "train_state=standard_q_only",
                flush=True,
            )

        epoch_learning_rate = float(
            optimizer.param_groups[0]["lr"]
        )

        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_start = time.time()

        # train
        net.train()

        # S2: 每个Epoch分别统计Direct、Diffusion、Joint三组Loss。
        train_loss_sum = 0.0
        train_direct_loss_sum = 0.0
        train_diffusion_loss_sum = 0.0
        train_count = 0

        train_old_flow_loss_sum = 0.0
        train_old_flow_mae_sum = 0.0
        train_old_flow_bias_sum = 0.0
        train_old_flow_count = 0

        train_t_audit_accum = (
            new_train_t_audit_accum()
        )

        train_p2_bin_accum = (
            new_p2_bin_accum()
        )


        train_total_batches = len(train_loader)
        if test_mode:
            train_total_batches = min(train_total_batches, 2)

        pbar = tqdm(
            train_loader,
            disable=not is_main_process(),
            total=train_total_batches,
            desc=f"train epoch {cur_epoch}",
        )

        train_time_accum = new_time_profile_accum()
        train_last_end = profile_now() if enable_time_profile else None

        train_complex_log_batches = make_quarter_log_batch_set(train_total_batches)

        for batch_idx, (
            x_hist,
            y_true,
            sample_id,
            dataset_profile,
        ) in enumerate(pbar):
            if test_mode and batch_idx >= 2:
                break

            do_complex_log = int(batch_idx) in train_complex_log_batches
            do_simple_log = should_print_simple_log(
                batch_idx=batch_idx,
                total_batches=train_total_batches,
            )

            time_profile = {
                key: 0.0
                for key in TIME_PROFILE_KEYS
            }
            dataset_profile_cpu = None

            if enable_time_profile:
                t_after_fetch = profile_now()

                time_profile["data_wait"] = (
                    t_after_fetch
                    - train_last_end
                )

                dataset_profile_cpu = (
                    dataset_profile
                    .detach()
                    .cpu()
                    .double()
                )

                if dataset_profile_cpu.ndim == 1:
                    dataset_profile_cpu = (
                        dataset_profile_cpu
                        .unsqueeze(0)
                    )

                for profile_idx, profile_key in enumerate(
                    DATASET_PROFILE_KEYS
                ):
                    time_profile[profile_key] = float(
                        dataset_profile_cpu[
                            :,
                            profile_idx,
                        ].sum().item()
                    )

                t_profile_ready = profile_now()

                time_profile["profile_prepare"] = (
                    t_profile_ready
                    - t_after_fetch
                )

                t0 = t_profile_ready
            else:
                t0 = None

            x_hist = (
                x_hist.to(
                    device,
                    non_blocking=True,
                ).float()
            )

            y_true = (
                y_true.to(
                    device,
                    non_blocking=True,
                ).float()
            )

            if enable_time_profile:
                t1 = profile_now()
                time_profile["h2d"] = t1 - t0
                t0 = t1

            optimizer.zero_grad(set_to_none=True)
            old_ukt_optimizer.zero_grad(set_to_none=True)

            if enable_time_profile:
                t1 = profile_now()
                time_profile["zero_grad"] = t1 - t0
                t0 = t1

            if (
                enable_time_profile
                and time_profile_ddp_pre_forward_barrier
                and is_dist_avail_and_initialized()
            ):
                barrier_start = profile_now()
                dist.barrier()
                barrier_end = profile_now()
                time_profile["ddp_pre_forward_wait"] = barrier_end - barrier_start
                t0 = barrier_end

            with torch.cuda.amp.autocast(
                enabled=(use_amp and device.type == "cuda")
            ):
                loss, metrics, y_base, residual_norm = net(
                    x_hist=x_hist,
                    y_true=y_true,
                    residual_stats=residual_stats,
                    max_min_list=max_min_list,
                    output_mask=output_mask,
                    delta_flow_stats=delta_flow_stats,
                    h_diff_tensor=h_diff_tensor,
                    compute_full_metrics=do_complex_log,
                    current_epoch=cur_epoch,
                    current_batch_index=batch_idx,
                )
            if enable_time_profile:
                t1 = profile_now()
                time_profile["forward_loss"] = t1 - t0
                t0 = t1

            # S2标准联合模式：直接对加权Joint Loss执行DDP backward。
            # 只有兼容旧版weak模式时，才额外提取Direct梯度并执行后续限制。
            # DDIM辅助梯度仍由Gradient Cache独立累计，不重复触发DDP reducer。
            weak_grads = None

            if joint_grad_mode == "weak":
                weak_grads = capture_direct_gradients(
                    (1.0 - joint_alpha) * metrics["_audit_old_loss_graph"],
                    old_ukt,
                )

            scaler.scale(loss).backward()

            ddim_ukt_active = (
                joint_alpha > 0.0
                and (lambda_ddim_center > 0.0 or lambda_ddim_amplitude > 0.0)
                and (batch_idx + 1) % ddim_center_every == 0
            )
            if ddim_ukt_active:
                with torch.no_grad():
                    vden_grad_sq = sum(
                        (p.grad.detach().float().square().sum()
                         for p in diffusion_ref.parameters() if p.grad is not None),
                        torch.zeros((), device=device),
                    )
                    amp_scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
                    vden_grad_norm = vden_grad_sq.sqrt().div(amp_scale)

                center_start = time.perf_counter()
                center_metrics = V35_apply_ddim_ukt_gradient_cache(
                    diffusion=diffusion_ref,
                    y_base=y_base, x_hist=x_hist,
                    residual_norm=residual_norm,
                    output_mask=output_mask,
                    residual_stats=residual_stats,
                    h_diff_tensor=h_diff_tensor,
                    scaler=scaler,
                    delta_flow_stats=delta_flow_stats,
                    diffusion_objective_weight=joint_alpha,
                )

                # 这是两项UKT约束合并后的参数梯度范数比；
                # 单项只额外记录Flow输出层的梯度范数，避免重复K2反传。
                center_metrics["ddim_center_to_vden_grad_ratio"] = (
                    center_metrics["ddim_center_grad_norm"]
                    / vden_grad_norm.clamp_min(1e-12)
                ).detach()

                metrics.update(center_metrics)

                # 训练与验证的Joint基础Loss采用相同定义。
                # 完整DDIM辅助约束只参与训练，其额外贡献独立记录。
                metrics["loss_with_aux"] = (
                    metrics["loss"]
                    + metrics["ddim_center_contrib"]
                    + metrics["ddim_amplitude_contrib"]
                )

                if is_main_process():
                    print(
                        "[V35_ddim_ukt_train] "
                        f"epoch={cur_epoch} batch={batch_idx} M={ddim_center_members} "
                        f"center_loss_raw_sv2={metric_float(metrics, 'ddim_center_loss_raw'):.6e} "
                        f"center_contrib={metric_float(metrics, 'ddim_center_contrib'):.6e} "
                        f"center_abs_m3s={metric_float(metrics, 'ddim_center_abs_m3s'):.6e} "
                        f"center_bias_m3s={metric_float(metrics, 'ddim_center_bias_m3s'):.6e} "
                        f"center_negative_rate={metric_float(metrics, 'ddim_center_negative_rate'):.4f} "
                        f"center_positive_rate={metric_float(metrics, 'ddim_center_positive_rate'):.4f} "
                        f"center_negative_abs_m3s={metric_float(metrics, 'ddim_center_negative_abs_m3s'):.6e} "
                        f"center_member_spread_m3s={metric_float(metrics, 'ddim_center_spread_m3s'):.6e} "
                        f"amplitude_loss_raw={metric_float(metrics, 'ddim_amplitude_loss_raw'):.6e} "
                        f"amplitude_contrib={metric_float(metrics, 'ddim_amplitude_contrib'):.6e} "
                        f"amplitude_abs_mean_m3s={metric_float(metrics, 'ddim_amplitude_abs_mean_m3s'):.6e} "
                        f"amplitude_abs_max_m3s={metric_float(metrics, 'ddim_amplitude_abs_max_m3s'):.6e} "
                        f"amplitude_trigger={metric_float(metrics, 'ddim_amplitude_trigger_rate'):.4f} "
                        f"true_abs_m3s={metric_float(metrics, 'ddim_amplitude_current_true_abs_m3s'):.6e} "
                        f"true_exceed={metric_float(metrics, 'ddim_amplitude_current_true_exceed_rate'):.4f} "
                        f"flow_grad_center/amplitude="
                        f"{metric_float(metrics, 'ddim_center_flow_grad_norm'):.6e}/"
                        f"{metric_float(metrics, 'ddim_amplitude_flow_grad_norm'):.6e} "
                        f"param_grad_combined_to_vden="
                        f"{metric_float(metrics, 'ddim_center_to_vden_grad_ratio'):.6e} "
                        f"replay_max_diff_sv={metric_float(metrics, 'ddim_center_replay_max_diff_sv'):.3e} "
                        f"elapsed_s={time.perf_counter() - center_start:.2f} "
                        f"lead_center_m3s={metrics['ddim_center_lead_m3s'].detach().cpu().tolist()} "
                        f"amplitude_trigger_lead={metrics['ddim_amplitude_trigger_lead'].detach().cpu().tolist()}",
                        flush=True,
                    )

            if enable_time_profile:
                t1 = profile_now()
                time_profile["backward"] = t1 - t0
                t0 = t1

            # 两套optimizer分别unscale，但统一执行/跳过。
            scaler.unscale_(optimizer)
            scaler.unscale_(old_ukt_optimizer)

            # 在任何梯度裁剪、限幅之前，检查两套模型的原始梯度。
            grads_finite_before_cap = all(
                bool(torch.isfinite(p.grad).all().item())
                for p in model_ref.parameters()
                if p.grad is not None
            )

            if is_dist_avail_and_initialized():
                finite_flag = torch.tensor(
                    int(grads_finite_before_cap),
                    device=device,
                    dtype=torch.int32,
                )
                dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
                grads_finite_before_cap = bool(finite_flag.item())

            if weak_grads is not None and grads_finite_before_cap:
                weak_grad_metrics = apply_weak_feedback_gradient_cap(
                    params=weak_grads[0], direct_grads=weak_grads[1],
                    max_ratio=weak_feedback_max_ratio,
                    clip_value=old_ukt_clip_value,
                )
                metrics.update(weak_grad_metrics)
                if do_complex_log and is_main_process():
                    print(
                        "[V34_weak_gradient] "
                        f"epoch={cur_epoch} batch={batch_idx} "
                        f"old_norm={weak_grad_metrics['weak_old_grad_norm']:.6e} "
                        f"diff_raw={weak_grad_metrics['weak_diff_grad_norm_raw']:.6e} "
                        f"ratio_raw={weak_grad_metrics['weak_feedback_raw_ratio']:.6e} "
                        f"ratio_applied={weak_grad_metrics['weak_feedback_applied_ratio']:.6e} "
                        f"cosine={weak_grad_metrics['weak_feedback_cosine']:.5f} "
                        f"scale={weak_grad_metrics['weak_feedback_scale']:.6e}",
                        flush=True,
                    )
            # 首个Batch审计Flow12是否实际更新到old UKT的rnn2。
            if batch_idx == 0 and grads_finite_before_cap:
                old_trainable = [
                    (name, param)
                    for name, param in old_ukt.rnn2.named_parameters()
                    if param.requires_grad
                ]
                missing_grads = [
                    name for name, param in old_trainable
                    if param.grad is None
                ]
                if missing_grads:
                    raise RuntimeError(
                        "Old UKT Flow12 missing rnn2 gradients: "
                        f"{missing_grads[:20]}"
                    )
                grad_sq = sum(
                    (param.grad.detach().float().square().sum()
                     for _, param in old_trainable),
                    torch.zeros((), device=device, dtype=torch.float32),
                )
                grad_norm = float(grad_sq.sqrt().item())
                if not np.isfinite(grad_norm) or grad_norm <= 0.0:
                    raise RuntimeError(
                        "Old UKT Flow12 rnn2 gradient norm invalid: "
                        f"{grad_norm}"
                    )
                if is_main_process():
                    print(
                        "[old_ukt_flow_gradient_check] "
                        f"epoch={cur_epoch} batch=0 "
                        f"rnn2_grad_norm={grad_norm:.6e} "
                        f"trainable_tensors={len(old_trainable)} "
                        f"gradient_source=Flow12_plus_V12_plus_{joint_grad_mode}_diffusion",
                        flush=True,
                    )
            # 原始梯度必须有限；限幅后的最终梯度也必须有限。
            grads_finite = bool(grads_finite_before_cap)

            if grads_finite:
                grads_finite = all(
                    bool(torch.isfinite(p.grad).all().item())
                    for p in model_ref.parameters()
                    if p.grad is not None
                )

            if is_dist_avail_and_initialized():
                flag = torch.tensor(
                    int(grads_finite),
                    device=device,
                    dtype=torch.int32,
                )
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                grads_finite = bool(flag.item())

            if grads_finite:
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        diffusion_ref.parameters(),
                        max_norm=grad_clip,
                    )

                torch.nn.utils.clip_grad_value_(
                    old_ukt.rnn2.parameters(),
                    clip_value=old_ukt_clip_value,
                )

            if enable_time_profile:
                t1 = profile_now()
                time_profile["grad_clip"] = t1 - t0
                t0 = t1

            if grads_finite:
                # alpha=0时不更新扩散网络，避免AdamW权重衰减或动量产生变化。
                if joint_alpha > 0.0:
                    scaler.step(optimizer)

                # alpha=1仍然更新old UKT：
                # 其梯度来自Diffusion Loss经y_base条件路径的反馈。
                scaler.step(old_ukt_optimizer)

                scaler.update()
                optimizer_step_applied = True
            else:
                if scaler.is_enabled():
                    scaler.update(new_scale=float(scaler.get_scale()) * 0.5)
                optimizer_step_applied = False

            if (
                optimizer_step_applied
                and joint_alpha > 0.0
                and is_main_process()
            ):
                ema.update(
                    diffusion_ref
                )

            if enable_time_profile:
                t1 = profile_now()
                time_profile["optimizer_step"] = t1 - t0
                t0 = t1

            # S2: 当前Batch的三组独立Loss。
            loss_value = float(metrics["loss"].item())
            direct_loss_value = float(metrics["joint_direct_loss"].item())
            diffusion_loss_value = float(metrics["joint_diffusion_loss"].item())

            # 按实际样本数加权，避免不同Batch大小影响Epoch平均值。
            local_bs = int(y_base.size(0))

            train_loss_sum += loss_value * local_bs
            train_direct_loss_sum += direct_loss_value * local_bs
            train_diffusion_loss_sum += diffusion_loss_value * local_bs
            train_count += local_bs

            train_old_flow_loss_sum += (
                float(metrics["old_ukt_flow_loss"].item()) * local_bs
            )
            train_old_flow_mae_sum += (
                float(metrics["old_ukt_flow_mae"].item()) * local_bs
            )
            train_old_flow_bias_sum += (
                float(metrics["old_ukt_flow_bias"].item()) * local_bs
            )
            train_old_flow_count += local_bs

            add_train_t_audit_accum(
                train_t_audit_accum,
                metrics,
                sample_count=int(
                    y_base.size(0)
                ),
            )
            add_p2_bin_accum(
                train_p2_bin_accum,
                metrics,
            )

            if enable_time_profile:
                t1 = profile_now()
                time_profile["metric_item"] = t1 - t0
                t0 = t1

            audit_metrics = None
            if enable_norm_audit and do_complex_log:
                audit_metrics = audit_normalization_batch(
                    y_true=y_true,
                    y_base=y_base,
                    residual_norm=residual_norm,
                    residual_stats=residual_stats,
                    max_min_list=max_min_list,
                    output_mask=output_mask,
                )
            if enable_time_profile:
                t1 = profile_now()
                time_profile["audit"] = t1 - t0
                t0 = t1


            if is_main_process():
                if do_simple_log:
                    simple_text = format_step_metrics_simple(
                        "train",
                        metrics,
                    )

                    pbar.set_description(
                        simple_text
                    )

                    print(
                        f"[train_step_simple] "
                        f"epoch={cur_epoch} "
                        f"batch={batch_idx} "
                        f"sample_id="
                        f"{sample_id_to_string(sample_id)} "
                        + simple_text,
                        flush=True,
                    )

                # 只在每个 epoch 的 0/25/50/75/100% 附近打印复杂日志。
                if do_complex_log:
                    full_text = format_step_metrics(
                        "train",
                        metrics,
                    )
                    if metric_float(metrics, "ddim_center_active") > 0:
                        print(
                            "[V35_ddim_ukt_leads] "
                            f"epoch={cur_epoch} batch={batch_idx} "
                            f"center_m3s={metrics['ddim_center_lead_m3s'].detach().cpu().tolist()} "
                            f"member_rms_m3s={metric_float(metrics, 'ddim_center_member_rms_m3s'):.6e} "
                            f"amplitude_trigger_lead={metrics['ddim_amplitude_trigger_lead'].detach().cpu().tolist()} "
                            f"combined_grad_norm={metric_float(metrics, 'ddim_center_grad_norm'):.6e} "
                            f"replay_max_diff_sv={metric_float(metrics, 'ddim_center_replay_max_diff_sv'):.3e}",
                            flush=True,
                        )

                    print(
                        f"[train_step_full] "
                        f"epoch={cur_epoch} "
                        f"batch={batch_idx} "
                        f"sample_id="
                        f"{sample_id_to_string(sample_id)} "
                        + full_text
                        + " "
                        + format_audit_metrics(
                            audit_metrics
                        ),
                        flush=True,
                    )

            if enable_time_profile:
                t_end = profile_now()
                time_profile["log"] = t_end - t0
                time_profile["total"] = (
                    t_end - train_last_end
                )

                local_sample_count = int(
                    y_base.size(0)
                )

                add_time_profile_sample(
                    train_time_accum,
                    time_profile,
                    sample_count=local_sample_count,
                    batch_idx=batch_idx,
                )

                if should_print_time_profile():
                    print(
                        format_time_profile(
                            split_name="train",
                            epoch=cur_epoch,
                            batch_idx=batch_idx,
                            sample_id=sample_id,
                            timings=time_profile,
                            accum=train_time_accum,
                            sample_count=local_sample_count,
                            dataset_profile=dataset_profile_cpu,
                        ),
                        flush=True,
                    )

                # 放在诊断打印之后更新，
                # 避免诊断print耗时被算入下一batch的data_wait。
                train_last_end = profile_now()
        if is_main_process():
            pbar.close()

        # valid
        net.eval()

        # validation与selftest统一使用当前原始训练模型。
        eval_model = diffusion_ref
        eval_model.eval()

        old_ukt.eval()
        valid_old_mse_sum = 0.0
        valid_v12_mse_sum = 0.0
        valid_old_mse_count = 0

        valid_old_flow_loss_sum = 0.0
        valid_old_flow_mae_sum = 0.0
        valid_old_flow_bias_sum = 0.0
        valid_old_flow_lead_mae_sum = torch.zeros(
            output_len,
            device=device,
            dtype=torch.float64,
        )

        # S2: 验证阶段采用与训练阶段一致的三组基础Loss定义。
        valid_loss_sum = 0.0
        valid_direct_loss_sum = 0.0
        valid_diffusion_loss_sum = 0.0
        valid_count = 0

        valid_fixed_bin_accum = (
            new_fixed_valid_bin_accum()
        )

        valid_total_batches = len(valid_loader)
        if test_mode:
            valid_total_batches = min(valid_total_batches, 2)

        with torch.no_grad():
            pbar = tqdm(
                valid_loader,
                disable=not is_main_process(),
                total=valid_total_batches,
                desc=f"valid epoch {cur_epoch}",
            )

            valid_time_accum = new_time_profile_accum()
            valid_last_end = profile_now() if enable_time_profile else None

            valid_complex_log_batches = make_quarter_log_batch_set(valid_total_batches)

            for batch_idx, (
                x_hist,
                y_true,
                sample_id,
                dataset_profile,
            ) in enumerate(pbar):
                if test_mode and batch_idx >= 2:
                    break

                do_complex_log = int(batch_idx) in valid_complex_log_batches
                do_simple_log = should_print_simple_log(
                    batch_idx=batch_idx,
                    total_batches=valid_total_batches,
                )

                time_profile = {
                    key: 0.0
                    for key in TIME_PROFILE_KEYS
                }
                dataset_profile_cpu = None

                if enable_time_profile:
                    t_after_fetch = profile_now()

                    time_profile["data_wait"] = (
                        t_after_fetch
                        - valid_last_end
                    )

                    dataset_profile_cpu = (
                        dataset_profile
                        .detach()
                        .cpu()
                        .double()
                    )

                    if dataset_profile_cpu.ndim == 1:
                        dataset_profile_cpu = (
                            dataset_profile_cpu
                            .unsqueeze(0)
                        )

                    for profile_idx, profile_key in enumerate(
                        DATASET_PROFILE_KEYS
                    ):
                        time_profile[profile_key] = float(
                            dataset_profile_cpu[
                                :,
                                profile_idx,
                            ].sum().item()
                        )

                    t_profile_ready = profile_now()

                    time_profile["profile_prepare"] = (
                        t_profile_ready
                        - t_after_fetch
                    )

                    t0 = t_profile_ready
                else:
                    t0 = None

                x_hist = (
                    x_hist.to(
                        device,
                        non_blocking=True,
                    ).float()
                )

                y_true = (
                    y_true.to(
                        device,
                        non_blocking=True,
                    ).float()
                )

                if enable_time_profile:
                    t1 = profile_now()
                    time_profile["h2d"] = t1 - t0
                    t0 = t1

                with torch.cuda.amp.autocast(
                    enabled=(old_ukt_use_amp and device.type == "cuda")
                ):
                    pred_all, y_base, h_base = old_ukt.forecast_joint_all(
                        x_hist,
                        history_len=input_len,
                        forecast_len=output_len,
                    )
                    old_labels = torch.cat((x_hist[:, 1:], y_true), dim=1)
                    valid_old_mse = F.mse_loss(
                        pred_all[:, :, 39:78].float(),
                        old_labels[:, :, 39:78].float(),
                    )

                valid_old_flow = compute_old_ukt_flow12_loss(
                    y_base=y_base,
                    y_true=y_true,
                    max_min_list=max_min_list,
                    output_mask=output_mask,
                    h_diff_tensor=h_diff_tensor,
                    lead_weights=old_ukt_flow_lead_weights,
                )

                valid_v12_mse = masked_old_v12_mse(
                    y_base, y_true, output_mask,
                )
                valid_v12_scaled = (
                    valid_v12_mse / old_v12_reference_scale
                )
                valid_v12_contrib = (
                    lambda_old_v12 * valid_v12_scaled
                )

                valid_bs = int(y_base.size(0))

                valid_old_mse_sum += (
                    float(valid_old_mse.item()) * valid_bs
                )
                valid_v12_mse_sum += (
                    float(valid_v12_mse.item()) * valid_bs
                )
                valid_old_mse_count += valid_bs

                valid_old_flow_loss_sum += (
                    float(valid_old_flow["loss"].item()) * valid_bs
                )
                valid_old_flow_mae_sum += (
                    float(valid_old_flow["mae_m3s"].item()) * valid_bs
                )
                valid_old_flow_bias_sum += (
                    float(valid_old_flow["bias_m3s"].item()) * valid_bs
                )
                valid_old_flow_lead_mae_sum += (
                    valid_old_flow["mae_lead_m3s"].double() * valid_bs
                )

                if enable_time_profile:
                    t1 = profile_now()
                    time_profile[
                        "old_ukt_online"
                    ] = t1 - t0
                    t0 = t1

                online_fields = (
                    build_online_residual_target(
                        y_true=y_true,
                        y_base=y_base,
                        max_min_list=max_min_list,
                        residual_stats=residual_stats,
                    )
                )

                residual_norm = online_fields[
                    "residual_norm"
                ]

                if enable_time_profile:
                    t1 = profile_now()
                    time_profile[
                        "online_residual_prepare"
                    ] = t1 - t0
                    t0 = t1

                if fixed_valid_diffusion:
                    (
                        valid_t_override,
                        valid_noise_override,
                    ) = build_fixed_validation_inputs(
                        sample_id=sample_id,
                        residual_norm=residual_norm,
                        valid_t_lookup=valid_t_lookup,
                    )
                else:
                    valid_t_override = None
                    valid_noise_override = None

                with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                    loss, metrics = compute_field_residual_diffusion_loss(
                        model=eval_model,
                        y_base=y_base,
                        x_hist=x_hist,
                        residual_norm=residual_norm,
                        output_mask=output_mask,
                        residual_stats=residual_stats,
                        delta_flow_stats=delta_flow_stats,
                        delta_flow_true_target=None,
                        max_min_list=max_min_list,
                        h_diff_tensor=h_diff_tensor,
                        compute_full_metrics=do_complex_log,
                        t_override=valid_t_override,
                        noise_override=valid_noise_override,
                    )
                if enable_time_profile:
                    t1 = profile_now()
                    time_profile["forward_loss"] = t1 - t0
                    t0 = t1

                diffusion_valid_loss = float(metrics["loss"].item())

                direct_valid_loss = (
                    float(lambda_old_flow12 * valid_old_flow["loss"].item())
                    + float(valid_v12_contrib.item())
                )

                loss_value = (
                    (1.0 - joint_alpha) * direct_valid_loss
                    + joint_alpha * diffusion_valid_loss
                )

                metrics["loss"] = loss_value
                metrics["old_ukt_mse"] = valid_old_mse.detach()
                metrics["old_ukt_v12_mse"] = valid_v12_mse.detach()
                metrics["old_ukt_v12_scaled"] = valid_v12_scaled.detach()
                metrics["old_ukt_v12_contrib"] = valid_v12_contrib.detach()
                metrics["old_ukt_flow_loss"] = valid_old_flow["loss"].detach()
                metrics["old_ukt_flow_contrib"] = (
                    lambda_old_flow12 * valid_old_flow["loss"]
                ).detach()
                metrics["old_ukt_flow_mae"] = valid_old_flow["mae_m3s"]
                metrics["old_ukt_flow_bias"] = valid_old_flow["bias_m3s"]
                metrics["old_ukt_flow_mae_lead"] = valid_old_flow["mae_lead_m3s"]
                metrics["diffusion_loss"] = diffusion_valid_loss
                if do_complex_log:
                    metrics["old_ukt_full_mse_diag"] = F.mse_loss(
                        pred_all.float(), old_labels.float(),
                    )
                    for name, start, end in (
                        ("u", 0, 39), ("temp", 78, 117),
                        ("salt", 117, 156), ("ssh", 156, 157),
                    ):
                        metrics[f"old_ukt_{name}_mse_diag"] = F.mse_loss(
                            pred_all[:, :, start:end].float(),
                            old_labels[:, :, start:end].float(),
                        )
                    metrics.update(v32_distribution_metrics(
                        residual_norm, output_mask,
                    ))

                local_valid_sample_count = int(
                    y_base.size(0)
                )

                # S2: 累计验证阶段Direct、Diffusion和Joint基础Loss。
                valid_loss_sum += (
                    loss_value * local_valid_sample_count
                )
                valid_direct_loss_sum += (
                    direct_valid_loss * local_valid_sample_count
                )
                valid_diffusion_loss_sum += (
                    diffusion_valid_loss * local_valid_sample_count
                )

                valid_count += (
                    local_valid_sample_count
                )

                add_fixed_valid_bin_accum(
                    valid_fixed_bin_accum,
                    t=(
                        metrics[
                            "valid_t_per_sample"
                        ]
                        if "valid_t_per_sample"
                        in metrics
                        else valid_t_override
                    ),
                    metrics=metrics,
                )

                if enable_time_profile:
                    t1 = profile_now()
                    time_profile["metric_item"] = t1 - t0
                    t0 = t1

                audit_metrics = None
                if enable_norm_audit and do_complex_log:
                    audit_metrics = audit_normalization_batch(
                        y_true=y_true,
                        y_base=y_base,
                        residual_norm=residual_norm,
                        residual_stats=residual_stats,
                        max_min_list=max_min_list,
                        output_mask=output_mask,
                    )
                if enable_time_profile:
                    t1 = profile_now()
                    time_profile["audit"] = t1 - t0
                    t0 = t1

                if is_main_process():
                    if do_simple_log:
                        simple_text = format_step_metrics_simple(
                            "valid",
                            metrics,
                        )

                        pbar.set_description(
                            simple_text
                        )

                        print(
                            f"[valid_step_simple] "
                            f"epoch={cur_epoch} "
                            f"batch={batch_idx} "
                            f"sample_id="
                            f"{sample_id_to_string(sample_id)} "
                            + simple_text,
                            flush=True,
                        )

                    # 只在每个 epoch 的 0/25/50/75/100% 附近打印复杂日志。
                    if do_complex_log:
                        full_text = format_step_metrics(
                            "valid",
                            metrics,
                        )

                        print(
                            f"[valid_step_full] "
                            f"epoch={cur_epoch} "
                            f"batch={batch_idx} "
                            f"sample_id="
                            f"{sample_id_to_string(sample_id)} "
                            + full_text
                            + " "
                            + format_audit_metrics(
                                audit_metrics
                            ),
                            flush=True,
                        )

                if enable_time_profile:
                    t_end = profile_now()
                    time_profile["log"] = t_end - t0
                    time_profile["total"] = (
                        t_end - valid_last_end
                    )

                    local_sample_count = int(
                        y_base.size(0)
                    )

                    add_time_profile_sample(
                        valid_time_accum,
                        time_profile,
                        sample_count=local_sample_count,
                        batch_idx=batch_idx,
                    )

                    if should_print_time_profile():
                        print(
                            format_time_profile(
                                split_name="valid",
                                epoch=cur_epoch,
                                batch_idx=batch_idx,
                                sample_id=sample_id,
                                timings=time_profile,
                                accum=valid_time_accum,
                                sample_count=local_sample_count,
                                dataset_profile=dataset_profile_cpu,
                            ),
                            flush=True,
                        )

                    # 放在诊断打印之后更新，
                    # 避免诊断print耗时被算入下一batch的data_wait。
                    valid_last_end = profile_now()

            if is_main_process():
                pbar.close()

        # S2: 所有GPU上的三组Train Loss平均值。
        avg_train_loss = reduce_epoch_loss(
            train_loss_sum,
            train_count,
        )

        avg_train_direct_loss = reduce_epoch_loss(
            train_direct_loss_sum,
            train_count,
        )

        avg_train_diffusion_loss = reduce_epoch_loss(
            train_diffusion_loss_sum,
            train_count,
        )

        avg_train_old_flow_loss = reduce_epoch_loss(
            train_old_flow_loss_sum,
            train_old_flow_count,
        )
        avg_train_old_flow_mae = reduce_epoch_loss(
            train_old_flow_mae_sum,
            train_old_flow_count,
        )
        avg_train_old_flow_bias = reduce_epoch_loss(
            train_old_flow_bias_sum,
            train_old_flow_count,
        )

        # S2: 所有GPU上的三组Validation Loss平均值。
        avg_valid_loss = reduce_epoch_loss(
            valid_loss_sum,
            valid_count,
        )

        avg_valid_direct_loss = reduce_epoch_loss(
            valid_direct_loss_sum,
            valid_count,
        )

        avg_valid_diffusion_loss = reduce_epoch_loss(
            valid_diffusion_loss_sum,
            valid_count,
        )

        avg_valid_old_ukt_mse = reduce_epoch_loss(
            valid_old_mse_sum,
            valid_old_mse_count,
        )

        avg_valid_v12_mse = reduce_epoch_loss(
            valid_v12_mse_sum,
            valid_old_mse_count,
        )
        avg_valid_old_flow_loss = reduce_epoch_loss(
            valid_old_flow_loss_sum,
            valid_old_mse_count,
        )
        avg_valid_old_flow_mae = reduce_epoch_loss(
            valid_old_flow_mae_sum,
            valid_old_mse_count,
        )
        avg_valid_old_flow_bias = reduce_epoch_loss(
            valid_old_flow_bias_sum,
            valid_old_mse_count,
        )

        lead_stats = torch.cat((
            valid_old_flow_lead_mae_sum,
            torch.tensor(
                [valid_old_mse_count],
                device=device,
                dtype=torch.float64,
            ),
        ))

        if is_dist_avail_and_initialized():
            dist.all_reduce(
                lead_stats,
                op=dist.ReduceOp.SUM,
            )

        avg_valid_old_flow_lead_mae = (
            lead_stats[:output_len]
            / lead_stats[-1].clamp_min(1.0)
        ).detach().cpu().tolist()

        valid_fixed_bin_stats = (
            reduce_fixed_valid_bin_accum(
                valid_fixed_bin_accum
            )
        )

        avg_valid_v_mae = float(
            valid_fixed_bin_stats[
                "overall"
            ][
                "v_mae"
            ]
        )

        avg_valid_flow_mae = float(
            valid_fixed_bin_stats[
                "overall"
            ][
                "pred_flow_mae"
            ]
        )

        train_t_audit_stats = (
            reduce_train_t_audit_accum(
                train_t_audit_accum
            )
        )
        train_p2_bin_stats = (
            reduce_p2_bin_accum(
                train_p2_bin_accum
            )
        )

        epoch_time = time.time() - epoch_start

        if is_main_process():
            if valid_initial_direct_cache is not None:
                initial_flow_mae = float(np.abs(
                    valid_initial_direct_cache["flow_direct_initial"]
                    - valid_initial_direct_cache["flow_true"]
                ).mean())
                if "initial_v12_masked_mse" in valid_initial_direct_cache:
                    original_v12_mse = float(
                        valid_initial_direct_cache["initial_v12_masked_mse"]
                    )
                    v12_comparison = (
                        f"initial_v12_mse={original_v12_mse:.6e} "
                        f"finetuned_v12_mse={avg_valid_v12_mse:.6e} "
                        f"v12_mse_ratio={avg_valid_v12_mse / max(original_v12_mse, 1e-12):.6f} "
                    )
                else:
                    v12_comparison = (
                        "initial_v12_mse=not_available "
                        f"finetuned_v12_mse={avg_valid_v12_mse:.6e} "
                    )
                print(
                    "[direct_vs_initial_valid] "
                    f"epoch={cur_epoch} "
                    f"initial_mae_m3s={initial_flow_mae:.6e} "
                    f"finetuned_mae_m3s={avg_valid_old_flow_mae:.6e} "
                    f"ratio={avg_valid_old_flow_mae / max(initial_flow_mae, 1e-12):.6f} "
                    f"{v12_comparison}"
                    "source=Valid313_full, select_by_valid_only",
                    flush=True,
                )
            print(
                "[epoch] "
                 f"epoch={cur_epoch} "
                f"train_loss={avg_train_loss:.6e} "
                f"valid_loss={avg_valid_loss:.6e} "
                f"train_direct_loss={avg_train_direct_loss:.6e} "
                f"valid_direct_loss={avg_valid_direct_loss:.6e} "
                f"train_diffusion_loss={avg_train_diffusion_loss:.6e} "
                f"valid_diffusion_loss={avg_valid_diffusion_loss:.6e} "
                f"joint_alpha={joint_alpha:.6f} "
                "loss_definition=joint_base_without_intermittent_ddim "
                f"valid_v_mae={avg_valid_v_mae:.6e} "
                f"valid_flow_mae={avg_valid_flow_mae:.6e} "
                f"train_old_flow12_loss_sv={avg_train_old_flow_loss:.6e} "
                f"train_old_flow_mae_m3s={avg_train_old_flow_mae:.6e} "
                f"train_old_flow_bias_m3s={avg_train_old_flow_bias:.6e} "
                f"valid_old_flow12_loss_sv={avg_valid_old_flow_loss:.6e} "
                f"valid_old_flow_mae_m3s={avg_valid_old_flow_mae:.6e} "
                f"valid_old_flow_bias_m3s={avg_valid_old_flow_bias:.6e} "
                f"valid_old_ukt_v23_mse_diag={avg_valid_old_ukt_mse:.6e} "
                f"valid_old_v12_mse={avg_valid_v12_mse:.6e} "
                f"old_ukt_lr={old_ukt_optimizer.param_groups[0]['lr']:.6e} "
                f"lr={epoch_learning_rate:.6e} "
                f"eval_weights=raw "
                f"time={epoch_time:.1f}s",
                flush=True,
            )

            print(
                "[old_ukt_flow_lead] "
                f"epoch={cur_epoch} "
                f"valid_mae_m3s={avg_valid_old_flow_lead_mae}",
                flush=True,
            )

            safe_append_text(
                os.path.join(save_path, "old_ukt_flow_metrics.tsv"),
                (
                    f"{cur_epoch}\t"
                    f"{avg_train_old_flow_loss:.8e}\t"
                    f"{avg_valid_old_flow_loss:.8e}\t"
                    f"{avg_valid_old_flow_mae:.8e}\t"
                    f"{avg_valid_old_flow_bias:.8e}\t"
                    f"{avg_valid_old_ukt_mse:.8e}\t"
                    f"{avg_valid_v12_mse:.8e}\n"
                ),
                header=(
                    "epoch\ttrain_flow12_smoothl1_sv\t"
                    "valid_flow12_smoothl1_sv\t"
                    "valid_flow_mae_m3s\t"
                    "valid_flow_bias_m3s\t"
                    "valid_v23_mse_diag\tvalid_v12_mse\n"
                ),
            )

            print(
                format_train_t_audit(
                    cur_epoch,
                    train_t_audit_stats,
                ),
                flush=True,
            )

            print_fixed_valid_bin_stats(
                epoch=cur_epoch,
                stats=valid_fixed_bin_stats,
            )

            print_p2_bin_stats(
                epoch=cur_epoch,
                stats=train_p2_bin_stats,
            )

            append_epoch_logs(
                save_path=save_path,
                epoch=cur_epoch,
                avg_train_loss=avg_train_loss,
                avg_valid_loss=avg_valid_loss,
                avg_train_direct_loss=avg_train_direct_loss,
                avg_valid_direct_loss=avg_valid_direct_loss,
                avg_train_diffusion_loss=avg_train_diffusion_loss,
                avg_valid_diffusion_loss=avg_valid_diffusion_loss,
                epoch_joint_alpha=joint_alpha,
                avg_valid_v_mae=avg_valid_v_mae,
                avg_valid_flow_mae=(
                    avg_valid_flow_mae
                ),
                epoch_learning_rate=(
                    epoch_learning_rate
                ),
                epoch_time=epoch_time,
            )

        if enable_time_profile:
            print_epoch_time_profile("train", cur_epoch, train_time_accum)
            print_epoch_time_profile("valid", cur_epoch, valid_time_accum)

        sampling_metrics = None
        sampling_should_stop = False

        if (
            enable_epoch_selftest
            and cur_epoch
            >= selftest_start_epoch
            and (
                (
                    cur_epoch
                    - selftest_start_epoch
                )
                % selftest_every
                == 0
            )
        ):
            if is_main_process():
                sampling_metrics = (
                    run_epoch_field_diffusion_selftest(
                        model=eval_model,
                        old_ukt=old_ukt,
                        selftest_loader=(
                            selftest_loader
                        ),
                        residual_stats=(
                            residual_stats
                        ),
                        max_min_list=(
                            max_min_list
                        ),
                        h_diff_tensor=(
                            h_diff_tensor
                        ),
                        output_mask=(
                            output_mask
                        ),
                        epoch=cur_epoch,
                        initial_direct_cache=selftest_initial_direct_cache,
                        ddim_amplitude_thresholds_m3s=(
                            delta_flow_stats["ddim_amplitude_q2d"].detach().cpu().reshape(-1).tolist()
                            if lambda_ddim_amplitude > 0.0 else None
                        ),
                    )
                )

            if is_dist_avail_and_initialized():
                dist.barrier()

        old_lr_before = float(old_ukt_optimizer.param_groups[0]["lr"])

        # 保留原有ReduceLROnPlateau调度器。
        # alpha=1时无Direct监督，改用实际参与优化的Joint验证Loss。
        old_scheduler_metric = (
            avg_valid_loss if joint_alpha == 1.0 else avg_valid_old_flow_loss
        )
        old_scheduler_metric_name = (
            "joint_valid_loss" if joint_alpha == 1.0 else "valid_flow_loss"
        )

        old_ukt_scheduler.step(old_scheduler_metric)

        old_lr_after = float(old_ukt_optimizer.param_groups[0]["lr"])

        if is_main_process():
            print(
                "[old_ukt_lr_scheduler] "
                f"epoch={cur_epoch} "
                f"monitor={old_scheduler_metric_name} "
                f"monitor_value={old_scheduler_metric:.6e} "
                f"lr_before={old_lr_before:.6e} lr_after={old_lr_after:.6e}",
                flush=True,
            )

        # alpha=0时扩散模型不更新，扩散学习率调度也不推进。
        if scheduler is not None and joint_alpha > 0.0:
            scheduler.step()

        next_learning_rate = float(
            optimizer.param_groups[0]["lr"]
        )

        rng_state_all = (
            gather_rng_states_for_checkpoint()
        )

        if is_main_process():
            cur_epoch_is_best_total = (
                float(avg_valid_loss)
                < float(best_valid_loss)
            )

            cur_epoch_is_best_v = (
                float(avg_valid_v_mae)
                < float(best_valid_v_score)
            )

            cur_epoch_is_best_flow = (
                float(
                    avg_valid_flow_mae
                )
                < float(
                    best_valid_flow_score
                )
            )

            sampling_v_ratio = None
            sampling_flow_ratio = None
            sampling_ssr = None
            sampling_flow_corr = None
            sampling_delta_flow_corr = None
            sampling_conditional_corr = None
            sampling_conditional_slope = None

            if sampling_metrics is not None:
                sampling_v_ratio = (
                    float(
                        sampling_metrics[
                            "sampling_v_mae"
                        ]
                    )
                    / max(
                        float(
                            sampling_metrics[
                                "sampling_direct_v_mae"
                            ]
                        ),
                        1e-12,
                    )
                )

                sampling_flow_ratio = (
                    float(
                        sampling_metrics[
                            "sampling_flow_mae"
                        ]
                    )
                    / max(
                        float(
                            sampling_metrics[
                                "sampling_direct_flow_mae"
                            ]
                        ),
                        1e-12,
                    )
                )

                sampling_ssr = float(
                    sampling_metrics[
                        "sampling_flow_ssr"
                    ]
                )

                sampling_flow_corr = float(
                    sampling_metrics[
                        "sampling_flow_corr"
                    ]
                )

                sampling_delta_flow_corr = float(
                    sampling_metrics[
                        "sampling_delta_flow_corr"
                    ]
                )

                sampling_conditional_corr = float(
                    sampling_metrics[
                        "sampling_conditional_corr"
                    ]
                )

                sampling_conditional_slope = float(
                    sampling_metrics[
                        "sampling_conditional_slope"
                    ]
                )

                print(
                    "[sampling_sanity] "
                    f"epoch={cur_epoch} "
                    f"v_ratio_diag="
                    f"{sampling_v_ratio:.6f} "
                    f"flow_ratio_diag="
                    f"{sampling_flow_ratio:.6f} "
                    f"flow_corr_diag="
                    f"{sampling_flow_corr:.6f} "
                    f"delta_flow_corr_diag="
                    f"{sampling_delta_flow_corr:.6f} "
                    f"conditional_corr_diag="
                    f"{sampling_conditional_corr:.6f} "
                    f"conditional_slope_diag="
                    f"{sampling_conditional_slope:.6f} "
                    f"fair_crps_diag="
                    f"{float(sampling_metrics['sampling_flow_fair_crps']):.6e} "
                    f"ssr_diag="
                    f"{sampling_ssr:.6f} "
                    "role=sanity_check_only "
                    "checkpoint_selection=false "
                    "early_stop=false",
                    flush=True,
                )

            if cur_epoch_is_best_total:
                best_valid_loss = float(
                    avg_valid_loss
                )

            if cur_epoch_is_best_v:
                best_valid_v_score = float(
                    avg_valid_v_mae
                )

            if cur_epoch_is_best_flow:
                best_valid_flow_score = float(
                    avg_valid_flow_mae
                )

        if is_main_process():
            raw_model_state = (
                build_model_state_dict_cpu(
                    diffusion_ref
                )
            )

            ema_model_state = (
                ema.build_model_state_dict(
                    diffusion_ref
                )
            )

            sampling_selection = {
                "policy": "selftest_sanity_check_only",
                "checkpoint_selection_from_selftest": False,
                "early_stop_enabled": False,

                "v_ratio_diag": (
                    None
                    if sampling_v_ratio is None
                    else float(sampling_v_ratio)
                ),

                "flow_ratio_diag": (
                    None
                    if sampling_flow_ratio is None
                    else float(sampling_flow_ratio)
                ),

                "flow_corr_diag": (
                    None
                    if sampling_flow_corr is None
                    else float(sampling_flow_corr)
                ),

                "delta_flow_corr_diag": (
                    None
                    if sampling_delta_flow_corr is None
                    else float(
                        sampling_delta_flow_corr
                    )
                ),

                "conditional_corr_diag": (
                    None
                    if sampling_conditional_corr is None
                    else float(
                        sampling_conditional_corr
                    )
                ),

                "conditional_slope_diag": (
                    None
                    if sampling_conditional_slope is None
                    else float(
                        sampling_conditional_slope
                    )
                ),

                "delta_flow_corr_lead_diag": (
                    None
                    if sampling_metrics is None
                    else list(
                        sampling_metrics[
                            "sampling_delta_flow_corr_lead"
                        ]
                    )
                ),

                "ssr_diag": (
                    None
                    if sampling_ssr is None
                    else float(sampling_ssr)
                ),

                "fair_crps_diag": (
                    None
                    if sampling_metrics is None
                    else float(
                        sampling_metrics[
                            "sampling_flow_fair_crps"
                        ]
                    )
                ),

                "final_inference_selection": (
                    "offline_multi_period_causal_validation_"
                    "then_sampler_tuning"
                ),

                "candidate_model_selection": (
                    "multi_period_causal_validation_"
                    "center_skill_first_raw_vs_ema"
                ),

                "sampler_tuning": (
                    "offline_validation_only_"
                    "checkpoint_x_ddim_steps_x_eta"
                ),

                "test_used_for_selection": False,
            }

            latest_obj = {
                "epoch": int(cur_epoch),
                "next_epoch": int(cur_epoch) + 1,

                # model_state_dict继续保存raw权重，兼容旧测试脚本。
                # 同时显式保存raw/EMA两套完整state_dict；
                # 最终使用哪一套由离线validation ensemble决定。
                "model_state_dict": raw_model_state,

                "raw_model_state_dict": raw_model_state,

                "ema_model_state_dict": ema_model_state,
                "old_ukt_state_dict": build_model_state_dict_cpu(old_ukt),
                "old_ukt_initial_state_dict_path": ukt_state_dict_path,
                "old_ukt_trainable_scope": "rnn2_only",
                "old_ukt_supervision": "UKT_Flow12_SmoothL1_plus_V12",
                "lambda_old_v12": float(lambda_old_v12),
                "old_v12_reference_scale": float(old_v12_reference_scale),
                "lambda_old_flow12": float(lambda_old_flow12),
                "lambda_energy": float(lambda_energy),
                "energy_quantile": float(energy_quantile),
                "energy_max_t": int(energy_max_t),
                "energy_thresholds_m3s": (
                    delta_flow_stats["energy_q2d"].detach().cpu().view(-1).tolist()
                    if lambda_energy > 0.0 else None
                ),
                "energy_scales_m3s": (
                    delta_flow_stats["energy_s2d"].detach().cpu().view(-1).tolist()
                    if lambda_energy > 0.0 else None
                ),
                "joint_alpha": float(joint_alpha),
                "joint_grad_mode": joint_grad_mode,
                "weak_feedback_max_ratio": float(weak_feedback_max_ratio),
                "lambda_ddim_center": float(lambda_ddim_center),
                "lambda_ddim_amplitude": float(lambda_ddim_amplitude),
                "ddim_amplitude_quantile": float(ddim_amplitude_quantile),

                "ddim_amplitude_thresholds_m3s": (
                    delta_flow_stats["ddim_amplitude_q2d"].detach().cpu().reshape(-1).tolist()
                    if lambda_ddim_amplitude > 0.0 else None
                ),

                "ddim_amplitude_scales_m3s": (
                    delta_flow_stats["ddim_amplitude_s2d"].detach().cpu().reshape(-1).tolist()
                    if lambda_ddim_amplitude > 0.0 else None
                ),

                "ddim_center_every": int(ddim_center_every),
                "ddim_center_members": int(ddim_center_members),
                "ddim_center_steps": int(ddim_center_steps),
                "ddim_center_grad_steps": int(ddim_center_grad_steps),

                "avg_valid_old_ukt_mse": float(avg_valid_old_ukt_mse),
                "avg_valid_old_v12_mse": float(avg_valid_v12_mse),
                "avg_valid_old_ukt_flow_loss": float(avg_valid_old_flow_loss),
                "avg_valid_old_ukt_flow_mae": float(avg_valid_old_flow_mae),
                "avg_valid_old_ukt_flow_bias": float(avg_valid_old_flow_bias),

                "ema_decay": float(
                    ema.decay
                ),

                "ema_num_updates": int(
                    ema.num_updates
                ),

                "preferred_inference_weights": (
                    "validation_select_raw_or_ema"
                ),

                "optimizer_state_dict": optimizer.state_dict(),
                "old_ukt_optimizer_state_dict": old_ukt_optimizer.state_dict(),
                "old_ukt_scheduler_state_dict": old_ukt_scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "scheduler_state_dict": (
                    scheduler.state_dict()
                    if scheduler is not None
                    else None
                ),

                "epoch_learning_rate": float(epoch_learning_rate),
                "next_learning_rate": float(next_learning_rate),

                "avg_train_loss": float(avg_train_loss),
                "avg_valid_loss": float(avg_valid_loss),

                "avg_train_direct_loss": float(avg_train_direct_loss),
                "avg_valid_direct_loss": float(avg_valid_direct_loss),

                "avg_train_diffusion_loss": float(avg_train_diffusion_loss),
                "avg_valid_diffusion_loss": float(avg_valid_diffusion_loss),

                "avg_valid_v_mae": float(avg_valid_v_mae),
                "avg_valid_flow_mae": float(
                    avg_valid_flow_mae
                ),

                "sampling_validation": sampling_metrics,
                "sampling_selection": sampling_selection,

                "best_valid_loss": float(best_valid_loss),
                "best_valid_total_loss": float(best_valid_loss),
                "best_valid_v_score": float(best_valid_v_score),
                "best_valid_flow_score": float(
                    best_valid_flow_score
                ),

                # 训练期16样本selftest仅作sanity check。
                # 最终inference checkpoint由离线完整valid集合选择。
                "checkpoint_role": "latest_training_state",
                "is_best_inference": False,
                "is_best": bool(cur_epoch_is_best_total),
                "is_best_total": bool(cur_epoch_is_best_total),
                "is_best_v": bool(cur_epoch_is_best_v),
                "is_best_flow": bool(cur_epoch_is_best_flow),

                "fixed_valid_bin_stats": valid_fixed_bin_stats,
                "train_t_audit": train_t_audit_stats,
                "train_p2_bin_stats": train_p2_bin_stats,
                "save_path": str(save_path),
                "save_path_base": str(save_path_base),
                "datetime_str": str(datetime_str),
                "model_version": MODEL_VERSION,
                "model_full_name": MODEL_FULL_NAME,
                "run_name": str(code_version),
                "code_version": str(code_version),
                "args_dict": dict(vars(args)),
                "rng_state_all": rng_state_all,

                "model_config": {
                    **build_current_resume_check_config(),

                    # 只记录当前实验标签，不再用硬编码版本字符串
                    # 作为checkpoint合法性判断依据。
                    "rfv_version": str(code_version),
                    "model_version": MODEL_VERSION,
                    "model_full_name": MODEL_FULL_NAME,

                    "residual_stats_path": residual_stats_path,
                    "x_hist_frames_path": x_hist_frames_path,
                    "residual_norm_space": "lead_channelwise_standardized",
                    "residual_raw_space": "physical_raw_v_only",
                    "y_base_space": "old_ukt_normalized",
                    "history_condition_space": (
                        "raw_input_normalized_full_12_frames"
                    ),


                    "structure_auxiliary_training": bool(
                        lambda_v_structure > 0.0
                    ),

                    "structure_loss_definition": (
                        "multiscale_signed_physical_v_residual_"
                        "masked_mae_full_2x_4x"
                    ),

                    "structure_scale_weights": list(
                        structure_scale_weights
                    ),

                    "structure_pool_sizes": [
                        1,
                        2,
                        4,
                    ],

                    "structure_ukt_region_boost": (
                        structure_ukt_region_boost
                    ),

                    "structure_ukt_region_definition": (
                        "existing_ukt_transport_support_"
                        "Vdepth0_28_H37_38_W21_25"
                    ),

                    "structure_timestep_weighting": (
                        "reuse_flow_piecewise_full_low_mid__"
                        "linear_transition_to_configured_floor__"
                        "configured_floor_high_noise"
                    ),

                    "structure_epoch_weighting": (
                        "none"
                    ),

                    "flow_auxiliary_training": bool(lambda_flow > 0.0),

                    "flow_loss_definition": (
                        "normalized_signed_total_UKT_flow_smoothl1"
                    ),

                    "flow_scale_source": (
                        "cache_train_per_lead_total_flow_std"
                    ),

                    "flow_timestep_weighting": (
                        "piecewise_full_low_mid__"
                        "linear_transition_to_configured_floor__"
                        "configured_floor_high_noise"
                    ),

                    "flow_epoch_weighting": (
                        "full_early__linear_transition__configured_min_late"
                    ),

                    "flow_epoch_anneal_start_epoch": (
                        flow_epoch_anneal_start_epoch
                    ),

                    "flow_epoch_anneal_end_epoch": (
                        flow_epoch_anneal_end_epoch
                    ),

                    "flow_epoch_min_weight": (
                        flow_epoch_min_weight
                    ),

                    "flow_label_cache_path": flow_label_cache_path,
                    "flow_label_assembly_sha256": (
                        _v31_inline_assembly_hash()
                    ),
                    "flow_label_assembly_config": copy.deepcopy(
                        FLOW_LABEL_ASSEMBLY_CONFIG
                    ),
                    "flow_label_allow_leakage": bool(
                        FLOW_LABEL_ASSEMBLY_CONFIG[
                            "allow_oracle_leakage"
                        ]
                    ),
                    "oracle_leakage_not_forecast": False,

                    "ukt_sensitive_denoise": False,

                    "input_perturbation": False,
                    "flow_crps_training": False,
                    "spread_training_loss": False,
                    "ssr_training_loss": False,
                    "min_snr_training": False,
                    "high_noise_oversampling": False,

                    "ema": True,

                    "ema_decay": float(
                        ema.decay
                    ),

                    "ema_update_policy": (
                        "after_each_successful_optimizer_step"
                    ),

                    "ema_inference_policy": (
                        "offline_validation_compare_raw_vs_ema"
                    ),

                    "selftest_split": selftest_split,
                    "selftest_num_samples": selftest_num_samples,
                    "selftest_batch_size": selftest_batch_size,
                    "selftest_num_members": selftest_num_members,
                    "selftest_sample_steps": selftest_sample_steps,
                    "selftest_sampler": selftest_sampler,
                    "selftest_eta": selftest_eta,
                    "selftest_corrector_diagnostics": (
                        selftest_corrector_diagnostics
                    ),
                    "selftest_probability_scores": (
                        "fair_crps_only"
                    ),
                    "selftest_role": "sanity_check_only",
                    "selftest_checkpoint_selection": False,
                    "ssr_role": "diagnostic_only",
                    "sampling_early_stop": False,

                    "final_checkpoint_selection": (
                        "offline_multi_period_causal_validation_"
                        "center_skill_first_then_probabilistic_metrics_"
                        "then_sampler_tuning"
                    ),

                    "candidate_model_selection": (
                        "multi_period_causal_validation_"
                        "center_skill_first_raw_vs_ema"
                    ),

                    "sampler_tuning": (
                        "offline_validation_only_"
                        "checkpoint_x_ddim_steps_x_eta"
                    ),

                    "test_used_for_selection": False,
                },

                "training_resume": {
                    "resume_supported": True,
                    "optimizer_saved": True,
                    "ema_saved": True,
                    "scaler_saved": True,
                    "scheduler_saved": scheduler is not None,
                    "rng_saved_per_rank": True,
                    "checkpoint_saved_after_epoch_end": True,
                    "batch_level_resume_supported": False,
                    "sampling_early_stop": False,
                },

                # checkpoint_format只表示文件schema，
                # 不再把具体RFV版本、loss或trajectory配置写死进去。
                "checkpoint_format": (
                    "conditional_diffusion_training_checkpoint_v2_raw_ema"
                ),
            }

            safe_torch_save(
                latest_obj,
                os.path.join(save_path, "latest.pt"),
                label="latest_resume_checkpoint",
            )

            if cur_epoch_is_best_total:
                save_analysis_candidate_checkpoint(
                    latest_obj=latest_obj,
                    filename="analysis_best_fixed_valid_total.pt",
                    best_type="analysis_fixed_valid_total",
                    metric_name="fixed_valid_loss",
                    metric_value=best_valid_loss,
                )

            if cur_epoch_is_best_v:
                save_analysis_candidate_checkpoint(
                    latest_obj=latest_obj,
                    filename="analysis_best_fixed_valid_V.pt",
                    best_type="analysis_fixed_valid_v",
                    metric_name="fixed_valid_v_mae",
                    metric_value=best_valid_v_score,
                )

            if cur_epoch_is_best_flow:
                save_analysis_candidate_checkpoint(
                    latest_obj=latest_obj,
                    filename="analysis_best_fixed_valid_flow.pt",
                    best_type="analysis_fixed_valid_flow",
                    metric_name="fixed_valid_flow_mae",
                    metric_value=best_valid_flow_score,
                )



            # V15显式保存early-training候选，
            # 避免像V14一样错过epoch10附近的优质sampling状态。
            # 具体epoch完全由命令行candidate_save_epochs控制；
            # 最终epoch无论是否在列表中都会保存。
            save_candidate_snapshot = bool(
                int(cur_epoch) in {
                    int(x)
                    for x in candidate_save_epochs
                }
                or int(cur_epoch)
                == int(epoch_num_local)
            )

            if save_candidate_snapshot:
                save_analysis_candidate_checkpoint(
                    latest_obj=latest_obj,
                    filename=f"candidate_epoch_{int(cur_epoch):04d}.pt",
                    best_type="periodic_epoch_snapshot",
                    metric_name="epoch",
                    metric_value=float(cur_epoch),
                    checkpoint_role="periodic_candidate",
                )

        if enable_joint_gradient_audit and (
            cur_epoch == 1 or cur_epoch % joint_gradient_audit_every == 0
        ):
            if is_main_process():
                v32_audit_rnn2_gradients(
                    model_ref, train_dataset, residual_stats, max_min_list,
                    output_mask, delta_flow_stats, h_diff_tensor, cur_epoch,
                )
        if is_dist_avail_and_initialized():
            dist.barrier()




# =============================================================================
# 9. Main
# =============================================================================

if __name__ == "__main__":
    if execution_mode == "initial_direct_flow_cache":
        run_initial_direct_flow_cache()
        if is_dist_avail_and_initialized():
            dist.destroy_process_group()
        raise SystemExit(0)

    if is_main_process():
        print(f"========== {MODEL_FULL_NAME} Training ==========")
        print(f"model_version      : {MODEL_VERSION}")
        print(f"run_name           : {code_version}")
        print(f"distributed        : {distributed}, rank/world_size={rank}/{world_size}, device={device}")
        print(f"input/output       : {input_len}/{output_len}")
        print(f"batch/epoch        : batch_size={batch_size}, epoch_num={epoch_num}")
        print(
            "reproducibility    : "
            f"experiment_seed={experiment_seed}, "
            f"cudnn_benchmark={cudnn_benchmark}, "
            f"cudnn_deterministic={cudnn_deterministic}, "
            f"deterministic_algorithms={deterministic_algorithms}"
        )
        if (
            train_sampler_mode
            == "block_shuffle_distributed"
        ):
            print(
                "train_sampler      : "
                "block_shuffle_distributed, "
                f"block_size={train_block_size}, "
                f"seed={train_sampler_seed}"
            )
        else:
            print(
                "train_sampler      : "
                "random_distributed, "
                f"seed={train_sampler_seed}"
            )
        print(
            "optim              : "
            f"diffusion_lr={lr}, old_ukt_lr={old_ukt_lr}, "
            f"joint_alpha={joint_alpha}, "
            f"joint_grad_mode={joint_grad_mode}, "
            f"weak_feedback_max_ratio={weak_feedback_max_ratio}, "
            f"lambda_ddim_center={lambda_ddim_center}, "
            f"center_negative_weight={ddim_center_negative_weight}, "
            f"center_positive_tolerance_sv={ddim_center_positive_tolerance_sv}, "
            f"lambda_ddim_amplitude={lambda_ddim_amplitude}, "
            f"ddim_amplitude_quantile={ddim_amplitude_quantile}, "
            f"ddim_center_every/members={ddim_center_every}/{ddim_center_members}, "
            f"ddim_center_steps/K={ddim_center_steps}/{ddim_center_grad_steps}, "
            f"weight_decay={weight_decay}, "
            f"amp={use_amp}, "
            f"grad_clip={grad_clip}"
        )
        print(
            "old_ukt_objective  : "
            f"future12_UKT_Flow_SmoothL1_in_Sv(lambda={lambda_old_flow12}), "
            f"Direct_lead_weights={old_ukt_flow_lead_weights}, "
            f"plus_V12_MSE(lambda={lambda_old_v12}), "
            f"joint_grad_mode={joint_grad_mode}"
        )

        print(
            "lr_scheduler       : "
            f"type={lr_scheduler}, "
            f"milestones={lr_milestones}, "
            f"gamma={lr_gamma}"
        )


        print(
            "model              : "
            "RFV1FieldResidualVAEStyleDiffusion "
            f"base={base_channels}, "
            f"time_dim={time_dim}, "
            f"steps={diffusion_steps}"
        )
        print(f"prediction_type    : {prediction_type}")
        print(
            "beta_schedule      : "
            f"{beta_schedule}, "
            f"beta_start={beta_start}, "
            f"beta_end={beta_end}, "
            f"zero_terminal_snr={rescale_betas_zero_snr}"
        )
        print(
            "mid_attention      : "
            f"spatial={use_mid_attention}, "
            f"temporal={use_temporal_mid_attention}, "
            f"groups={groups}, "
            f"dropout={dropout}, "
            f"out_init_std={out_init_std}"
        )


        print(
            "loss_weights       : "
            f"v_denoise={lambda_v_denoise}, "
            f"v_structure={lambda_v_structure}, "
            f"flow_base={lambda_flow}, "
            f"flow_t_start/end/floor="
            f"{flow_high_noise_start_t}/"
            f"{flow_high_noise_end_t}/"
            f"{flow_high_noise_min_weight}, "
            f"flow_epoch_start/end/min="
            f"{flow_epoch_anneal_start_epoch}/"
            f"{flow_epoch_anneal_end_epoch}/"
            f"{flow_epoch_min_weight}, "
            "scale=train_per_lead_total_std, "
            f"flow_lead_weights={flow_lead_weights}, "
            f"p2_gamma={p2_gamma}, "
            f"p2_k={p2_k}"
        )

        print(
            "flow_stats         : "
            f"batch_size={flow_stats_batch_size}, "
            f"cache={flow_label_cache_path}, "
            "assembly=inline_python_config, "
            f"assembly_sha256={_v31_inline_assembly_hash()}, "
            f"leakage_allowed="
            f"{FLOW_LABEL_ASSEMBLY_CONFIG['allow_oracle_leakage']}, "
            f"distribution_audit={enable_flow_distribution_audit}"
        )


        print(
            f"dataset_dir        : "
            f"{rfv1_dataset_dir}"
        )
        print(
            f"x_hist_frames      : "
            f"{x_hist_frames_path}"
        )
        print(
            f"x_hist_start_idx   : "
            f"{x_hist_frames_start_idx}"
        )
        print(
            f"old_ukt_ckpt       : "
            f"{ukt_state_dict_path}"
        )
        print(
            "old_ukt_training   : "
            f"strict_load={old_ukt_strict_load}, "
            f"use_amp={old_ukt_use_amp}, "
            f"trainable_scope=rnn2_only, lambda_old_v12={lambda_old_v12}, "
            f"lambda_old_flow12={lambda_old_flow12}, "
            f"old_ukt_lr={old_ukt_lr}, joint_grad_mode={joint_grad_mode}, "
            f"weak_feedback_max_ratio={weak_feedback_max_ratio}"
        )


        print(
            f"residual_stats     : "
            f"{residual_stats_path}"
        )



        print(
            "selftest           : "
            f"enable={enable_epoch_selftest}, "
            f"every={selftest_every}, "
            f"start={selftest_start_epoch}, "
            f"split={selftest_split}, "
            f"samples={selftest_num_samples}, "
            f"members={selftest_num_members}, "
            f"steps={selftest_sample_steps}, "
            f"sampler={selftest_sampler}, "
            f"eta={selftest_eta}, "
            "role=sanity_check_only, "
            "scores=V/Flow ratio+center_corr+lead_corr+"
            "conditional_corr/slope+fair_crps+global/lead_SSR+"
            "minmax/80%/90%_coverage+rank_hist+bias; "
            "trajectory/sampler_sensitivity=offline_only"
        )

        print(
            f"mask/log           : "
            f"ocean_loss={use_ocean_mask_loss}, "
            f"mask_noise={mask_noise}, "
            f"mask_condition={mask_condition}, "
            f"mask_generated={mask_generated_residual}, "
            f"simple_log=first/every_{log_every}/last, "
            f"full_log=0%/25%/50%/75%/100%, "
            f"enable_norm_audit={enable_norm_audit}"
        )
        print(
            "time_profile       : "
            f"enable={enable_time_profile}, "
            f"sync_cuda={time_profile_sync_cuda}, "
            f"rank0_only={time_profile_rank0_only}, "
            f"warmup_batches={time_profile_warmup_batches}, "
            f"ddp_pre_forward_barrier="
            f"{time_profile_ddp_pre_forward_barrier}, "
            f"print_dataset_each="
            f"{time_profile_print_dataset_each}"
        )
        print(f"resume             : enable={resume}, ckpt={resume_ckpt}, extra_epochs={resume_extra_epochs}, save_dir={resume_save_dir}")
        print(f"save_path          : {save_path}")
        print("===================================================================", flush=True)
        if not os.path.isdir(
            rfv1_dataset_dir
        ):
            raise FileNotFoundError(
                f"rfv1_dataset_dir not found: "
                f"{rfv1_dataset_dir}"
            )

        if not os.path.isfile(
            ukt_state_dict_path
        ):
            raise FileNotFoundError(
                "ukt_state_dict_path not found: "
                f"{ukt_state_dict_path}"
            )

        if not os.path.isfile(
            x_hist_frames_path
        ):
            raise FileNotFoundError(
                f"x_hist_frames_path not found: "
                f"{x_hist_frames_path}"
            )

        if not os.path.isfile(
            residual_stats_path
        ):
            raise FileNotFoundError(
                f"residual_stats_path not found: "
                f"{residual_stats_path}"
            )
    if is_dist_avail_and_initialized():
        dist.barrier()

    residual_stats = load_residual_stats(
        stats_path=residual_stats_path,
        target_device=device,
    )

    map_path = get_path(
        DATA_01_DIRECTORY,
        "UKT",
        "soda_whole",
        "tool_data",
        "soda_map.mat",
    )
    map_tensor = torch.tensor(
        scipy.io.loadmat(map_path).get("map")
    ).double().to(device)

    h_diff_tensor = torch.as_tensor(
        torch.load(
            get_path(
                DATA_01_DIRECTORY,
                "UKT",
                "soda_whole",
                "tool_data",
                "h_diff.pt",
            )
        ),
        dtype=torch.float32,
        device=device,
    )

    max_min_list = torch.as_tensor(
        torch.load(
            get_path(
                DATA_01_DIRECTORY,
                "UKT",
                "soda_whole",
                "tool_data",
                "max_min_list_soda.pt",
            )
        ),
        dtype=torch.float32,
        device=device,
    )

    output_mask = build_output_mask_from_map(map_tensor).to(device)

    old_ukt = build_frozen_old_ukt(
        state_dict_path=ukt_state_dict_path,
        map_tensor=map_tensor,
    )

    # V30启动时只检查一次旧UKT新旧接口的一致性。
    # 不参与训练，不重复运行于每个Batch。
    if is_main_process():
        audit_dataset = RFV1FieldResidualDataset(
            sample_ids=[get_data_splits()["train_sample_ids"][0]],
            x_hist_frames_path=x_hist_frames_path,
            x_hist_frames_start_idx=x_hist_frames_start_idx,
            input_len=input_len,
            output_len=output_len,
        )

        audit_x_hist = (
            audit_dataset[0][0]
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
        )

        with torch.no_grad():
            with torch.cuda.amp.autocast(
                enabled=(
                    old_ukt_use_amp
                    and device.type == "cuda"
                )
            ):
                audit_old_y = old_ukt.forecast_y_base(
                    input_tensor=audit_x_hist,
                    history_len=input_len,
                    forecast_len=output_len,
                )

                audit_new_y, audit_h_base = (
                    old_ukt.forecast_y_base_and_h_base(
                        input_tensor=audit_x_hist,
                        history_len=input_len,
                        forecast_len=output_len,
                    )
                )

        audit_abs_diff = (
            audit_new_y.float()
            - audit_old_y.float()
        ).abs()

        audit_max_diff = audit_abs_diff.max().item()
        audit_mean_diff = audit_abs_diff.mean().item()

        print(
            "[V30_oldUKT_audit] "
            f"y_base_max_abs_diff={audit_max_diff:.8e} "
            f"y_base_mean_abs_diff={audit_mean_diff:.8e} "
            f"H_base_shape={tuple(audit_h_base.shape)}",
            flush=True,
        )

        if not torch.allclose(
            audit_new_y,
            audit_old_y,
            rtol=1e-5,
            atol=1e-5,
        ):
            raise RuntimeError(
                "V30 old UKT interface audit failed: "
                "new y_base differs from original forecast_y_base"
            )

        del (
            audit_x_hist,
            audit_old_y,
            audit_new_y,
            audit_h_base,
            audit_abs_diff,
        )

    if is_dist_avail_and_initialized():
        dist.barrier()

    # V32: 严禁Flow监督缓存构建或加载；Test415不进入训练。
    if flow_label_cache_mode != "off":
        raise ValueError("V32 requires --flow_label_cache_mode off")

    # 所有rank在扩散模型初始化前使用同一个seed。
    # 旧UKT已经构建并加载完成，因此不会让旧UKT构建过程
    # 消耗的随机数影响from-scratch diffusion初始化。
    set_global_random_seed(
        experiment_seed
    )

    net = uktdiff_model.RFV1FieldResidualVAEStyleDiffusion(
        condition_channels=157,
        history_len=input_len,
        residual_channels=39,
        base_channels=base_channels,
        time_dim=time_dim,
        diffusion_steps=diffusion_steps,
        prediction_type=prediction_type,
        beta_start=beta_start,
        beta_end=beta_end,
        beta_schedule=beta_schedule,
        rescale_betas_zero_snr=(
            rescale_betas_zero_snr
        ),
        groups=groups,
        dropout=dropout,
        use_mid_attention=use_mid_attention,
        use_temporal_mid_attention=(
            use_temporal_mid_attention
        ),
        out_init_std=out_init_std,
        corrector_condition_channels=(
            corrector_condition_channels
        ),
        corrector_spatial_channels=(
            corrector_spatial_channels
        ),
        corrector_tcn_layers=(
            corrector_tcn_layers
        ),
        corrector_use_ukt_condition=(
            corrector_use_ukt_condition
        ),
    ).to(device)

    # V30使用NoCorrector。
    net.corrector_enabled = False

    if not enable_corrector:
        net.corrector.requires_grad_(
            False
        )

    # 与旧UKT使用完全一致的V物理反归一化参数。
    # 这些参数作为Buffer跟随模型保存。
    net.set_ukt_flow_scaling(
        max_min_list
    )

    if is_main_process():
        print(
            "[RFV29] Corrector configuration "
            f"enabled={enable_corrector} "
            f"condition_channels={corrector_condition_channels} "
            f"spatial_channels={corrector_spatial_channels} "
            f"tcn_layers={corrector_tcn_layers} "
            f"flow_context={corrector_use_ukt_condition} "
            f"lambda_v={lambda_corrector_v} "
            f"lambda_flow={lambda_corrector_flow} "
            f"trainable_parameters="
            f"{sum(p.numel() for p in net.corrector.parameters() if p.requires_grad)}",
            flush=True,
        )

    # V32: 所有可训练参数必须位于统一DDP forward内。
    net = V32JointTrainModel(old_ukt=old_ukt, diffusion=net).to(device)
    if distributed:
        net = DDP(
            net,
            device_ids=[local_rank],
            find_unused_parameters=False,
            broadcast_buffers=False,
        )

    # 模型参数初始化和DDP同步完成后，
    # 为不同rank建立不同但完全可复现的训练随机流。
    # diffusion noise / timestep
    # 不应在所有rank上使用完全相同的随机序列。
    set_global_random_seed(
        experiment_seed
        + 1_000_003 * int(rank)
    )

    epoch_num_run = 1 if test_mode else epoch_num

    train_test(
        net=net,
        old_ukt=old_ukt,
        epoch_num_local=epoch_num_run,
        batch_size_local=batch_size,
        residual_stats=residual_stats,
        max_min_list=max_min_list,
        h_diff_tensor=h_diff_tensor,
        map_tensor=map_tensor,
        output_mask=output_mask,
    )

    if is_dist_avail_and_initialized():
        dist.destroy_process_group()
