import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder
from layers.TGU import TGULayer, TGUAttention
from layers.Embed import DataEmbedding_inverted
import numpy as np
import math

class ChannelAttention(nn.Module):
    """通道注意力机制，来自CBAM"""
    def __init__(self, channel, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False)
        )
        
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).squeeze(-1).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1).squeeze(-1))
        out = avg_out + max_out
        return torch.sigmoid(out).unsqueeze(-1).unsqueeze(-1)

class SpatialAttention(nn.Module):
    """空间注意力机制，来自CBAM"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return torch.sigmoid(x)

class DataAwareGating(nn.Module):
    """数据感知门控机制，动态调整GMLP和注意力机制的权重"""
    def __init__(self, d_model, max_seq_len=1024):
        super(DataAwareGating, self).__init__()
        self.d_model = d_model
        
        # 数据特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 2),  # 2个权重(GMLP权重和注意力权重)
        )
        
        # 序列长度感知层
        self.seq_len_encoder = nn.Sequential(
            nn.Linear(1, d_model // 8),
            nn.ReLU(),
            nn.Linear(d_model // 8, 2)  # 2个权重调整参数
        )
        
    def forward(self, x, pred_len, seq_len):
        # x: [B, N, D]
        # 提取数据特征
        avg_feature = torch.mean(x, dim=1)  # [B, D]
        base_weights = self.feature_extractor(avg_feature)  # [B, 2]
        
        # 预测长度编码
        len_ratio = torch.tensor([[pred_len / seq_len]], device=x.device).float()  # [1, 1]
        len_weights = self.seq_len_encoder(len_ratio)  # [1, 2]
        
        # 合并权重
        final_weights = F.softmax(base_weights + len_weights, dim=-1)  # [B, 2]
        
        return final_weights

class CBAMAttentionLayer(nn.Module):
    """基于CBAM的注意力层"""
    def __init__(self, d_model, reduction_ratio=16, spatial_kernel_size=7):
        super(CBAMAttentionLayer, self).__init__()
        self.d_model = d_model
        
        # 通道注意力
        self.channel_attention = ChannelAttention(d_model, reduction_ratio)
        
        # 空间注意力
        self.spatial_attention = SpatialAttention(kernel_size=spatial_kernel_size)
        
        # 输入投影和输出投影
        self.input_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x, attn_mask=None):
        # x: [B, N, D]
        # 调整为CBAM预期的输入格式 [B, C, H, W]
        # 我们将序列视为一维空间维度，所以形状为 [B, D, N, 1]
        b, n, d = x.shape
        x_proj = self.input_proj(x)
        x_reshaped = x_proj.transpose(1, 2).unsqueeze(-1)  # [B, D, N, 1]
        
        # 应用通道注意力
        ca_weight = self.channel_attention(x_reshaped)
        ca_out = ca_weight * x_reshaped
        
        # 应用空间注意力
        sa_weight = self.spatial_attention(ca_out)
        sa_out = sa_weight * ca_out
        
        # 重新格式化回 [B, N, D]
        out = sa_out.squeeze(-1).transpose(1, 2)
        out = self.output_proj(out)
        
        return out, None

class AdaptiveMixLayer(nn.Module):
    """自适应混合GMLP和CBAM注意力的层"""
    def __init__(self, d_model, seq_len, pred_len, d_ff=None, dropout=0.1, activation="gelu"):
        super(AdaptiveMixLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        
        # GMLP分支 (using TGU)
        self.gmlp_layer = TGULayer(d_model, seq_len, d_ff, dropout, activation)
        
        # CBAM注意力分支
        self.cbam_layer = CBAMAttentionLayer(d_model)
        
        # 数据感知门控
        self.gating = DataAwareGating(d_model)
        
        # 层标准化
        self.norm1 = nn.LayerNorm(d_model)
        
        # FFN部分
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.seq_len = seq_len
        self.pred_len = pred_len
        
    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # x: [B, N, D]
        
        # 计算混合权重
        mix_weights = self.gating(x, self.pred_len, self.seq_len)  # [B, 2]
        gmlp_weight = mix_weights[:, 0].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
        cbam_weight = mix_weights[:, 1].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1]
        
        # GMLP分支
        gmlp_out, _ = self.gmlp_layer(x, attn_mask, tau, delta)
        
        # CBAM分支
        cbam_out, _ = self.cbam_layer(x, attn_mask)
        
        # 动态混合两个分支
        mixed_out = gmlp_weight * gmlp_out + cbam_weight * cbam_out
        
        # 残差连接和标准化
        out = x + self.dropout(mixed_out)
        out = self.norm1(out)
        
        # FFN部分
        ff_out = self.feed_forward(out)
        out = out + ff_out
        out = self.norm2(out)
        
        return out, None

class PredictionLengthAdapter(nn.Module):
    """基于预测长度的自适应机制"""
    def __init__(self, d_model, breakpoints=[96, 192, 336, 720]):
        super(PredictionLengthAdapter, self).__init__()
        self.breakpoints = breakpoints
        self.length_embeddings = nn.Embedding(len(breakpoints)+1, 2)
        
    def get_length_category(self, pred_len):
        for i, bp in enumerate(self.breakpoints):
            if pred_len <= bp:
                return torch.tensor([i], device=self.length_embeddings.weight.device)
        return torch.tensor([len(self.breakpoints)], device=self.length_embeddings.weight.device)
        
    def forward(self, pred_len):
        length_category = self.get_length_category(pred_len)
        length_bias = self.length_embeddings(length_category)
        return F.softmax(length_bias, dim=-1).squeeze(0)  # [2]

class DatasetAdapter(nn.Module):
    """针对不同数据集特性的自适应组件"""
    def __init__(self, d_model, num_datasets=10):
        super(DatasetAdapter, self).__init__()
        self.dataset_embeddings = nn.Embedding(num_datasets, d_model)
        self.dataset_specific_gates = nn.Parameter(torch.ones(num_datasets, 2))
        
    def forward(self, x, dataset_id):
        # 默认dataset_id为0如果未提供
        if dataset_id is None:
            dataset_id = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            
        # 获取数据集特定偏置
        dataset_emb = self.dataset_embeddings(dataset_id).unsqueeze(1)  # [B, 1, D]
        
        # 获取数据集特定门控偏好
        dataset_gates = F.softmax(self.dataset_specific_gates[dataset_id], dim=-1)  # [B, 2]
        
        return dataset_emb, dataset_gates

class Model(nn.Module):
    """AdaMixFormer: 自适应混合GMLP和注意力机制的时间序列预测模型"""
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm

        # 嵌入层
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        
        # 自适应混合层
        self.encoder = Encoder(
            [
                AdaptiveMixLayer(
                    configs.d_model,
                    configs.seq_len,
                    configs.pred_len,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        
        # 预测长度适配器
        self.pred_len_adapter = PredictionLengthAdapter(configs.d_model)
        
        # 数据集适配器
        self.dataset_adapter = DatasetAdapter(configs.d_model)
        
        # 预测器
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        # 记录可能的数据集ID
        self.dataset_map = {
            "ETTh1": 0, "ETTh2": 1, "ETTm1": 2, "ETTm2": 3,
            "traffic": 4, "weather": 5, "exchange": 6, "solar": 7, "ECL": 8
        }

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, dataset_name=None):
        if self.use_norm:
            # 标准化
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape # B L N
        B = x_enc.shape[0]
        
        # 获取数据集ID（如果提供）
        dataset_id = None
        if dataset_name is not None and dataset_name in self.dataset_map:
            dataset_id = torch.tensor([self.dataset_map[dataset_name]] * B, device=x_enc.device)
        
        # 嵌入
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        
        # 如果提供了数据集ID，添加数据集特定嵌入
        if dataset_id is not None:
            dataset_emb, _ = self.dataset_adapter(enc_out, dataset_id)
            enc_out = enc_out + dataset_emb
        
        # 编码器前向传播
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # 投影到预测长度
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]

        # 反标准化
        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, dataset_name=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec, dataset_name)
        return dec_out[:, -self.pred_len:, :] 