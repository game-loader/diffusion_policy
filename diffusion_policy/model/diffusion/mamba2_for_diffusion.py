import math
import logging
from typing import Union, Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb

try:
    from .mamba2 import Mamba2, Mamba2Config, RMSNorm
except ImportError:
    # Fallback for running this file as a script without package context
    from diffusion_policy.model.diffusion.mamba2 import Mamba2, Mamba2Config, RMSNorm

logger = logging.getLogger(__name__)

class Mamba2Block(nn.Module):
    """
    一个标准的 Residual Block: Norm -> Mamba2 -> Residual
    """
    def __init__(self, config: Mamba2Config, device=None):
        super().__init__()
        self.norm = RMSNorm(config.d_model, device=device)
        self.mixer = Mamba2(config, device=device)

    def forward(self, x):
        # x: (B, L, D)
        # Mamba2 return (y, h), we only need y for training/diffusion
        output, _ = self.mixer(self.norm(x))
        return x + output

class Mamba2ForDiffusion(ModuleAttrMixin):
    def __init__(self,
            input_dim: int,
            output_dim: int,
            horizon: int,
            n_obs_steps: int = None,
            cond_dim: int = 0,
            n_layer: int = 12,
            n_emb: int = 768,
            p_drop_emb: float = 0.1,
            # Mamba2 specific args
            d_state: int = 64,    # SSM state dimension
            d_conv: int = 1,      # Local convolution width
            expand: int = 2,      # Block expansion factor
            headdim: int = 64,    # Head dimension
            chunk_size: int = 5, # SSD chunk size
            time_as_cond: bool = True,
            obs_as_cond: bool = False,
        ) -> None:
        super().__init__()

        # 1. 计算 Token 数量
        if n_obs_steps is None:
            n_obs_steps = horizon
        
        T = horizon
        T_cond = 1 # Time token
        if not time_as_cond:
            # 如果时间不作为独立条件，它就拼在序列最前面，不算 Condition 部分的长度逻辑
            T += 1
            T_cond -= 1
            
        obs_as_cond = cond_dim > 0
        if obs_as_cond:
            assert time_as_cond, "Observation conditioning currently requires time_as_cond=True"
            T_cond += n_obs_steps

        # 2. 构建 Embedding Stem
        self.input_emb = nn.Linear(input_dim, n_emb)
        # 虽然 Mamba 是 SSM 不需要显式位置编码，但在 Diffusion Policy 中加入 PosEmb 通常效果更好
        self.pos_emb = nn.Parameter(torch.zeros(1, T + max(T_cond, 0), n_emb))
        self.drop = nn.Dropout(p_drop_emb)

        # 条件编码
        self.time_emb = SinusoidalPosEmb(n_emb)
        self.cond_obs_emb = None
        if obs_as_cond:
            self.cond_obs_emb = nn.Linear(cond_dim, n_emb)

        # 3. 配置 Mamba2
        # 创建 Mamba2Config
        self.mamba_config = Mamba2Config(
            d_model=n_emb,
            n_layer=n_layer,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            chunk_size=chunk_size,
            # vocab_size 在这里没用，因为我们不是语言模型，但Config需要这个字段
            vocab_size=100 
        )

        # 堆叠 Mamba Layers
        self.layers = nn.ModuleList([
            Mamba2Block(self.mamba_config) for _ in range(n_layer)
        ])
        
        # 最终输出 norm
        self.norm_f = RMSNorm(n_emb)

        # 4. Decoder Head
        self.head = nn.Linear(n_emb, output_dim)

        # 常量保存
        self.horizon = horizon
        self.time_as_cond = time_as_cond
        self.obs_as_cond = obs_as_cond
        self.T_cond = T_cond
        self.chunk_size = chunk_size

        # 初始化权重
        self.apply(self._init_weights)
        logger.info(
            "number of parameters: %e", sum(p.numel() for p in self.parameters())
        )

    def _init_weights(self, module):
        # 仿照 Mamba 和 Transformer 的初始化策略
        if isinstance(module, nn.Linear):
            if hasattr(module, 'weight'):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, Mamba2ForDiffusion):
            nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)


    def configure_optimizers(self, 
            learning_rate: float=1e-4, 
            betas: Tuple[float, float]=(0.9,0.95)):
        optimizer = torch.optim.AdamW(
                self.parameters(), lr=learning_rate, betas=betas
        )
        return optimizer

    def forward(self, 
        sample: torch.Tensor, 
        timestep: Union[torch.Tensor, float, int], 
        cond: Optional[torch.Tensor]=None, **kwargs):
        """
        sample: (B,T,input_dim)
        timestep: (B,) or int
        cond: (B, n_obs_steps, cond_dim)
        """
        # 1. 处理时间步
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])
        
        time_emb = self.time_emb(timesteps).unsqueeze(1) # (B, 1, n_emb)

        # 2. 处理输入特征 Embedding
        input_emb = self.input_emb(sample) # (B, T, n_emb)

        # 3. 拼接序列 (Conditioning)
        # Mamba 是类似于 decoder-only 的结构，条件需要放在序列前面
        if self.time_as_cond:
            # 构造 [Time, Obs, Trajectory]
            cond_list = [time_emb]
            if self.obs_as_cond:
                if cond is None:
                    raise ValueError("cond is required when cond_dim > 0")
                cond_obs_emb = self.cond_obs_emb(cond) # (B, n_obs, n_emb)
                cond_list.append(cond_obs_emb)
            
            cond_tokens = torch.cat(cond_list, dim=1)
            # 拼接完整序列
            x = torch.cat([cond_tokens, input_emb], dim=1)
            
            # 记录生成的轨迹是从第几个 token 开始的，用于最后截取输出
            start_idx = cond_tokens.shape[1]
        else:
            # 类似 BERT 模式: [Time, Trajectory]
            # 这里的 Time 仅仅作为一个特殊的 token
            x = torch.cat([time_emb, input_emb], dim=1)
            start_idx = 1

        # 4. 添加位置编码
        # x shape: (B, SeqLen, n_emb)
        seq_len = x.shape[1]
        if seq_len > self.pos_emb.shape[1]:
            # 简单的保护，如果序列过长（虽然通常不会）
            x = x + self.pos_emb[:, :seq_len, :]
        else:
            x = x + self.pos_emb[:, :seq_len, :]
        
        x = self.drop(x)

        # 5. Padding for Mamba2 Chunking
        # Mamba2 的 ssd 实现要求序列长度能被 chunk_size 整除
        remainder = seq_len % self.chunk_size
        if remainder != 0:
            pad_len = self.chunk_size - remainder
            # 在序列末尾进行 padding
            x = F.pad(x, (0, 0, 0, pad_len), value=0.0)
        else:
            pad_len = 0

        # 6. Pass through Mamba Layers
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm_f(x)

        # 7. Unpadding and Slicing
        if pad_len > 0:
            x = x[:, :-pad_len, :] # 去掉 Padding
        
        # 截取属于 sample (trajectory) 部分的输出
        # 我们只需要预测动作部分的噪声/去噪结果
        x = x[:, start_idx:, :]

        # 8. Output Head
        x = self.head(x) # (B, T, output_dim)
        
        return x

def test():
    print("Testing Mamba2ForDiffusion...")
    
    # Case 1: No Obs condition
    model = Mamba2ForDiffusion(
        input_dim=16,
        output_dim=16,
        horizon=8,
        n_obs_steps=4,
        cond_dim=0,
        n_layer=2,
        n_emb=64,
        chunk_size=16 # 为了方便测试，设小一点
    )
    opt = model.configure_optimizers()
    
    batch_size = 2
    sample = torch.randn(batch_size, 8, 16)
    timestep = torch.randint(0, 100, (batch_size,))
    
    out = model(sample, timestep)
    print(f"Case 1 Output shape: {out.shape}")
    assert out.shape == (batch_size, 8, 16)

    # Case 2: With Obs condition
    model = Mamba2ForDiffusion(
        input_dim=16,
        output_dim=16,
        horizon=8,
        n_obs_steps=4,
        cond_dim=10,
        n_layer=2,
        n_emb=64,
        chunk_size=16,
        obs_as_cond=True,
        time_as_cond=True
    )
    cond = torch.randn(batch_size, 4, 10)
    
    out = model(sample, timestep, cond)
    print(f"Case 2 Output shape: {out.shape}")
    print("out now", out)
    assert out.shape == (batch_size, 8, 16)
    
    print("Test Passed!")

if __name__ == "__main__":
    test()
