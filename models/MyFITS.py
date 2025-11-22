import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        # 基本参数
        self.seq_len = configs.seq_len      # 输入长度
        self.pred_len = configs.pred_len    # 预测长度
        self.channels = configs.enc_in      # 通道数
        self.individual = getattr(configs, 'individual', False)

        # 主导频率数（直接用 cut_freq）
        self.dominance_freq = configs.cut_freq
        # 长度比例，用于简单的能量补偿
        self.length_ratio = (self.seq_len + self.pred_len) / self.seq_len

        # ===== 频率上采样层 =====
        # 使用复数 Linear 在频域做插值（和你原来保持一致）
        out_freq_len = int(self.dominance_freq * self.length_ratio)

        if self.individual:
            # 每个通道一个 Linear：[F] -> [out_F]
            self.freq_upsampler = nn.ModuleList([
                nn.Linear(self.dominance_freq,
                          out_freq_len).to(torch.cfloat)
                for _ in range(self.channels)
            ])
        else:
            # 所有通道共享一组 Linear
            self.freq_upsampler = nn.Linear(
                self.dominance_freq,
                out_freq_len
            ).to(torch.cfloat)

    def forward(self, x):
        """
        x: [B, seq_len, C]
        返回:
            y: [B, pred_len, C]  —— 供官方框架直接使用
        """
        B, L, C = x.shape
        assert L == self.seq_len, f"seq_len mismatch: got {L}, expect {self.seq_len}"
        assert C == self.channels, f"channels mismatch: got {C}, expect {self.channels}"

        # ===== 1. RIN 标准化（按样本维度） =====
        x_mean = torch.mean(x, dim=1, keepdim=True)              # [B,1,C]
        x_centered = x - x_mean
        x_var = torch.var(x_centered, dim=1, keepdim=True) + 1e-5
        x_norm = x_centered / torch.sqrt(x_var)                  # [B,L,C]

        # ===== 2. rFFT 到频域 =====
        # rfft 输出形状: [B, L_fft, C]，L_fft = L//2 + 1
        specx = torch.fft.rfft(x_norm, dim=1)                    # complex
        # 只保留前 dominance_freq 个频率分量
        specx_low = specx[:, 0:self.dominance_freq, :]           # [B, F, C]

        # ===== 3. 频率上采样（插值到更长的频率轴） =====
        if self.individual:
            out_F = int(self.dominance_freq * self.length_ratio)
            # [B, out_F, C]
            specxy_up = torch.zeros(
                (B, out_F, C),
                dtype=specx_low.dtype,
                device=specx_low.device
            )
            for i in range(self.channels):
                # 取第 i 个通道的频谱: [B, F]
                spec_c = specx_low[:, :, i]
                # 通过对应的 Linear: [B, out_F]
                out_c = self.freq_upsampler[i](spec_c)
                # 回填到 [B, out_F, C] 的第 i 个通道
                specxy_up[:, :, i] = out_c
        else:
            # 共享 Linear：
            # specx_low: [B, F, C] -> [B, C, F]
            specx_low_perm = specx_low.permute(0, 2, 1)
            # 过 Linear: [B, C, F] -> [B, C, out_F]
            specxy_up = self.freq_upsampler(specx_low_perm)
            # -> [B, out_F, C]
            specxy_up = specxy_up.permute(0, 2, 1)

        # ===== 4. 零填充到目标 rFFT 长度 =====
        # 对长度 (seq_len + pred_len) 的实信号做 rfft，其长度应为:
        # L_fft_full = (seq_len + pred_len)//2 + 1
        fft_len_full = (self.seq_len + self.pred_len) // 2 + 1

        specxy_full = torch.zeros(
            (B, fft_len_full, C),
            dtype=specxy_up.dtype,
            device=specxy_up.device
        )
        # 只在前 specxy_up.size(1) 个频率位置填入
        specxy_full[:, 0:specxy_up.size(1), :] = specxy_up

        # ===== 5. irFFT 回到时域 =====
        # 指定 n=seq_len+pred_len，确保长度一致
        low_xy = torch.fft.irfft(
            specxy_full,
            n=self.seq_len + self.pred_len,
            dim=1
        )  # [B, seq_len+pred_len, C]

        # 能量补偿（你的原始做法）
        low_xy = low_xy * self.length_ratio

        # ===== 6. 反标准化 =====
        # x_var, x_mean: [B,1,C]，会 broadcast 到 [B,L_out,C]
        xy = low_xy * torch.sqrt(x_var) + x_mean   # [B, seq_len+pred_len, C]

        # ===== 7. 只返回未来 pred_len 步给官方框架 =====
        y = xy[:, -self.pred_len:, :]              # [B, pred_len, C]

        return xy,low_xy* torch.sqrt(x_var)
