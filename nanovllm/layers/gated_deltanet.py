"""Gated DeltaNet —— Qwen3.5 的线性注意力层（复用 Qwen3-Next 的门控 delta 规则）。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
为什么要它：Qwen3.5 是 3:1 混合栈 —— 每 4 层里 3 层是这种线性注意力，1 层才是
全注意力。线性注意力【不缓存随长度增长的 KV】，而是维护一个【固定大小的循环状态】
S（形状 [num_v_heads, key_head_dim, value_head_dim]）。这就是 Qwen3.5 长上下文省
显存的根源，也是它和你现在 PagedAttention 体系最不兼容的地方：

  全注意力层：KV 随 token 数线性增长 -> 走 block_manager 分页池
  线性注意力层：状态大小恒定，与序列长度无关 -> 走"每序列一个 state buffer"

所以本层【不调用】store_kvcache / gather_kv_for_decode，而是从 context 里拿到本层
本序列的 recurrent state（+ 一个 conv 的滑动窗口 state），算完写回。

数学（gated delta rule，逐 token 递推形式，先看懂这个再做 chunked 并行）：
  记第 t 步：k_t,q_t ∈ R^{d_k}，v_t ∈ R^{d_v}，衰减 a_t∈(0,1)（标量/每head），
  写入强度 β_t∈(0,1)。状态 S ∈ R^{d_k × d_v}：
      S_t = a_t * S_{t-1} + β_t * k_t (v_t - k_t^T S_{t-1})^T     # delta 修正项
      o_t = q_t^T S_t
  （不同实现的 a_t/β_t 位置略有差异，以目标 modeling_qwen3_5.py 为准。）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

依赖回退：官方用 causal_conv1d / fla 的融合内核；这里先纯 PyTorch 跑通正确性，
性能以后再换内核。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanovllm.layers.linear import ReplicatedLinear
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.utils.context import get_context


def _qk_l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match HF/FLA: add epsilon to squared norm, preserving input dtype."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


#: prefill 用分块并行（True）还是逐 token 递推（False）。
#: 2026-08-05 起为 True：test_chunked_gdn.py 16/16 通过（fp32 下误差 ~1e-7，容差 2e-4）。
#: 保留开关的理由：逐 token 版是 chunk 版唯一的正确性参照，出了问题能一行切回去
#: 对比，不用 git stash 来回倒。
GDN_USE_CHUNK = True

#: 分块大小。64 是常见默认，太小 kernel 数降不下来、太大 A_t 动态范围过大。
GDN_CHUNK_SIZE = 64


class GatedDeltaNet(nn.Module):
    """线性注意力层。接口与 Qwen3Attention 对齐：forward(positions, hidden_states)。

    config 关键字段（以目标模型 config.json 为准，命名可能带 linear_ 前缀）：
      linear_key_head_dim=128, linear_value_head_dim=128,
      linear_num_key_heads=16, linear_num_value_heads=32,
      linear_conv_kernel_dim=4
    """

    def __init__(self, config):
        super().__init__()
        self.k_head_dim = config.linear_key_head_dim
        self.v_head_dim = config.linear_value_head_dim
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.conv_kernel = config.linear_conv_kernel_dim
        hidden_size = config.hidden_size

        # 结构已对着官方 modular_qwen3_5.py / modeling_qwen3_5.py 核过（见下面各处 ★）。
        # 官方的属性名是 head_k_dim / head_v_dim / key_dim / value_dim，这里沿用本项目的
        # k_head_dim / v_head_dim / q_dim 等 —— 只是内部命名，不影响权重加载
        # （权重名由 in_proj_* / conv1d / A_log / dt_bias / norm / out_proj 决定）。
        self.q_dim = self.num_k_heads * self.k_head_dim
        self.k_dim = self.num_k_heads * self.k_head_dim
        self.v_dim = self.num_v_heads * self.v_head_dim

        self.beta_dim = self.num_v_heads
        self.a_dim = self.num_v_heads
        self.gate_dim = self.num_v_heads * self.v_head_dim

        self.conv_dim = self.q_dim + self.k_dim + self.v_dim

        # ★ 对齐官方 Qwen3.5：**四个独立投影**，不是 Qwen3-Next 的两个融合投影。
        #   modular_qwen3_5.py 里明写 `del self.in_proj_qkvz` / `del self.in_proj_ba`，
        #   并把 fix_query_key_value_ordering 改成 raise（"Not needed for Qwen3.5 Series"）。
        #     in_proj_qkv -> q | k | v，宽度 key_dim*2 + value_dim
        #     in_proj_z   -> z(gate)，宽度 value_dim
        #     in_proj_b   -> beta，宽度 num_v_heads
        #     in_proj_a   -> a(decay)，宽度 num_v_heads
        #   独立投影意味着**没有 GQA 交错布局**，split 出来直接就是扁平的 q|k|v，
        #   不需要按 num_k_heads 分组再 reshape（那是 Qwen3-Next 的事）。
        #   权重名与 HF 同名，loader 走同名 copy_，无需改映射。
        self.in_proj_qkv = ReplicatedLinear(hidden_size, self.q_dim + self.k_dim + self.v_dim)
        self.in_proj_z = ReplicatedLinear(hidden_size, self.gate_dim)
        self.in_proj_b = ReplicatedLinear(hidden_size, self.beta_dim)
        self.in_proj_a = ReplicatedLinear(hidden_size, self.a_dim)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.conv_kernel,
                                 groups=self.conv_dim, padding=0, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNorm(self.v_head_dim, config.rms_norm_eps)
        self.out_proj = ReplicatedLinear(self.num_v_heads * self.v_head_dim, hidden_size)

        # 本层在混合栈里的层号（model 组装时赋值），用于从 context 取本层的 state。
        self.layer_idx: int | None = None

    # -------- 两条路径：prefill(chunked 并行) / decode(单步递推) --------

    def _recurrent_step(self, q, k, v, a, beta, state):
        """单 token 递推一步（decode 用）。state: [B, num_v_heads, k_head_dim, v_head_dim]。

        ★ 顺序：先衰减，再算 delta（已对着官方 torch_recurrent_gated_delta_rule 核过）：
              q  = q * k_head_dim**-0.5    # ← 别漏，见下
              S' = a * S_{t-1}
              v' = (v - k^T S') * beta     # beta 乘在 delta 上
              S_t = S' + k ⊗ v'
              o_t = q^T S_t
          两种顺序在 a≈1 时数值接近，a 偏小时差异明显 —— 短 prompt 看不出来，
          长 prompt 越跑越偏。属静默算错，别"顺手"改回去。

        ★ q 的缩放：官方在递推前做 `query = query * (q.shape[-1] ** -0.5)`。
          k_head_dim=128 时是 ×0.088 —— 漏了输出会整体偏大一个量级，而且不报错。
          注意它缩放的是 **L2 normalize 之后**的 q（l2norm 在函数开头）。

        ★ fp32：官方把 q/k/v/beta/g 全部 `.to(torch.float32)` 后再递推，最后才转回。
          递推是 T 步累乘累加，bf16 的 8 位尾数会攒出可见误差。

        GQA：num_k_heads < num_v_heads 时把 k/q 沿 head 维 repeat_interleave 到 num_v_heads。
        q:     [B, num_k_heads, k_head_dim]（已 L2 normalize）
        k:     [B, num_k_heads, k_head_dim]（已 L2 normalize）
        v:     [B, num_v_heads, v_head_dim]
        a:     [B, num_v_heads]
        beta:  [B, num_v_heads]
        state: [B, num_v_heads, k_head_dim, v_head_dim]（fp32）
        """
        if self.num_k_heads < self.num_v_heads:
            repeat = self.num_v_heads //  self.num_k_heads
            q = q.repeat_interleave(repeat, dim = 1)
            k = k.repeat_interleave(repeat, dim = 1)

        # 递推全程 fp32（state buffer 本身就是 fp32，见 model_runner 的 state_dtype）
        q = q.float() * (self.k_head_dim ** -0.5)
        k = k.float()
        v = v.float()
        a = a.float().unsqueeze(2).unsqueeze(2)
        beta = beta.float().unsqueeze(2)

        state = a * state

        # v' = (v - k^T S') * beta —— beta 乘在 delta 上，不是乘在外积上
        kv_mem = (k.unsqueeze(2) @ state).squeeze(2)      # [B, H, v_head_dim]
        delta = (v - kv_mem) * beta

        state = state + k.unsqueeze(3) @ delta.unsqueeze(2)

        o = (q.unsqueeze(2) @ state).squeeze(2)
        return o, state

    def _recurrent_scan(self, q, k, v, a, beta, state):
        """逐 token 递推整条序列 —— golden reference，也是 USE_CHUNK=False 时的实现。

        就是把原先内联在 forward 里的 for 循环提出来。**保留它不是冗余**：
        chunk 版的正确性只能靠和它逐元素对比来验证（见 test_chunked_gdn.py）。

        入参（原始形状，GQA 未 repeat、q 未缩放 —— _recurrent_step 内部会做）：
            q, k    : [T, num_k_heads, k_head_dim]（已 L2 normalize）
            v       : [T, num_v_heads, v_head_dim]
            a, beta : [T, num_v_heads]，a 已是 exp(g)
            state   : [1, num_v_heads, k_head_dim, v_head_dim]，fp32
        返回：
            o       : [T, num_v_heads, v_head_dim]（fp32）
            state   : 同入参形状的最终状态
        """
        outs = []
        for t in range(q.shape[0]):
            o_t, state = self._recurrent_step(
                q[t:t + 1], k[t:t + 1], v[t:t + 1],
                a[t:t + 1], beta[t:t + 1], state,
            )
            outs.append(o_t)
        return torch.cat(outs, dim=0), state

    def _chunked_forward(self, q, k, v, a, beta, state, chunk_size: int = 64, g=None):
        """分块并行递推 —— 接口与 _recurrent_scan **完全一致**（刻意的，为了可互换对比）。

        ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
        ┃ 为什么要它：现在 prefill 逐 token 起 kernel。4096 token × 36 个线性层 ┃
        ┃ ≈ 百万量级 kernel launch，长 prompt 实验跑不出来。这不是"优化"，是做   ┃
        ┃ benchmark 的前提。                                                    ┃
        ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

        块间仍串行传 state（递推的本质依赖跑不掉），但**块内 chunk_size 个 token 用矩阵
        运算一次算完**，kernel 数从 O(T) 降到 O(T/chunk_size)。

        实现方式：**直接复用官方 torch_chunk_gated_delta_rule 的数学**
        （transformers/models/qwen3_5/modeling_qwen3_5.py:234-311），只改张量布局
        （官方 [B,H,T,D] -> 我们 [T,H,D]，无 batch 维）。不自己推导的理由：块内那套
        UT 变换（三角求逆）写错了不报错、只是结果静默偏掉，而官方版本有 HF 测试覆盖。

        与官方的两处刻意差异：
          - 官方内部做 query*Dk**-0.5，我们在进块前一次做完；
          - g 优先用 forward 传下来的 log 域衰减，没传才 log(a) 反推（后者 a≈1 时掉精度）。
        """
        T = q.shape[0]
        # GQA repeat 在此统一做掉。（_recurrent_step 内部自己做，_recurrent_scan 不受影响。）
        if self.num_k_heads < self.num_v_heads:
            repeat = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(repeat, dim=1)
            k = k.repeat_interleave(repeat, dim=1)

        q = q.float() * (self.k_head_dim ** -0.5)
        k = k.float()
        v = v.float()
        beta = beta.float()
        # ★ 衰减一律在 log 域累加：A_t = ∏a_j 在 a 偏小、C=64 时会下溢到 0，
        #   而比值 A_t/A_j = exp(G_t - G_j) 指数有界。直接 cumprod 的症状是 0/0 -> nan。
        g = a.float().log() if g is None else g.float()

        H, Dk, Dv = q.shape[1], q.shape[2], v.shape[2]

        # 官方按 chunk_size 整数倍 pad。pad 位 g=0、k=v=0，对输出和末状态贡献都是 0，
        # 比"让 kernel 支持短块"省事且不易错，代价只是末块几十个 token 白算。
        # T 短于一块时把块缩到 T：否则 T=1 也要 pad 到 64、跑 64 轮 UT 循环。
        # 结果不受影响（块大小只影响并行粒度，不影响数学 —— 测试里有 chunk_size 无关性一项）。
        chunk_size = min(chunk_size, T)
        pad = (chunk_size - T % chunk_size) % chunk_size
        if pad:
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            beta = F.pad(beta, (0, 0, 0, pad))
            g = F.pad(g, (0, 0, 0, pad))
        T_pad = T + pad
        nc = T_pad // chunk_size

        # [T,H,D] -> [H,nc,C,D]：head 提到最前，序列切块
        def to_chunks(x, D):
            return x.reshape(nc, chunk_size, H, D).permute(2, 0, 1, 3)

        v_beta = to_chunks(v * beta[:, :, None], Dv)
        k_beta = to_chunks(k * beta[:, :, None], Dk)
        q = to_chunks(q, Dk)
        k = to_chunks(k, Dk)
        v = to_chunks(v, Dv)
        g = g.reshape(nc, chunk_size, H).permute(2, 0, 1).cumsum(dim=-1)  # [H,nc,C]
        # 块内因果衰减 exp(G_i - G_j)。两次 tril 是官方写法：先 tril 再 exp 会把上三角的
        # exp(0)=1 填出来，所以 exp 后要再 tril 一次抹掉 —— 少一次就等于给未来 token 开了后门。
        decay_mask = (g[..., :, None] - g[..., None, :]).tril().exp().tril()   # [H,nc,C,C]

        # ── UT 变换（块内三角依赖）──
        # v'_t 依赖同块内 j<t 已写进 S 的内容，展开后等价于左乘 (I + tril(K_β Kᵀ ⊙ decay))⁻¹。
        # 官方用逐行累加显式构造这个单位下三角阵的逆（modeling_qwen3_5.py:277-282），
        # 比 torch.inverse 稳且省。这段是全函数最不该自己重写的地方。
        # 抹掉**对角及以上**（diagonal=0 的 triu 含对角）：这个矩阵是 (I+M)⁻¹ 里的 M，
        # 必须是严格下三角，对角留着就不是单位下三角阵了。
        diag_and_up = torch.triu(
            torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
        attn = -((k_beta @ k.transpose(-1, -2)) * decay_mask).masked_fill(diag_and_up, 0)
        for i in range(1, chunk_size):
            row = attn[..., i, :i].clone()
            sub = attn[..., :i, :i].clone()
            attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)

        v_ut = attn @ v_beta                                  # 块内净写入量（已含 β）
        k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))   # 用来扣除进块状态的贡献

        # 显式建而不用 zeros_like(v)：v 是 permute 出来的非连续视图，
        # zeros_like 默认 preserve_format 会继承那套 stride，末尾 reshape 白拷一次。
        o = torch.zeros(H, nc, chunk_size, Dv, device=q.device, dtype=q.dtype)
        S = state[0].float()                                  # [H,Dk,Dv]
        for i in range(nc):
            q_i, k_i = q[:, i], k[:, i]
            # decay_mask 已是下三角（含对角），所以这里不用再 mask：
            # 对角项 j==t 必须留着，o_t 用的是**更新后**的 S_t。
            attn_i = q_i @ k_i.transpose(-1, -2) * decay_mask[:, i]
            v_new = v_ut[:, i] - k_cumdecay[:, i] @ S          # delta 修正：扣掉状态里已存的
            o[:, i] = (q_i * g[:, i, :, None].exp()) @ S + attn_i @ v_new
            S = (S * g[:, i, -1, None, None].exp()
                 + (k_i * (g[:, i, -1, None] - g[:, i]).exp()[..., None]).transpose(-1, -2) @ v_new)

        # [H,nc,C,Dv] -> [T,H,Dv]，切掉 pad
        o = o.permute(1, 2, 0, 3).reshape(T_pad, H, Dv)[:T]
        return o, S[None]

    def _causal_conv(self, x, conv_state=None):
        """depthwise 因果卷积。prefill 走 self.conv1d（截掉右侧 padding）；
        decode 用 conv_state 做长度=kernel 的滑动窗口递推。返回 (y, new_conv_state)。

        x : [T, conv_dim]
        split 后（扁平通道，未分 head）：
        q    : [T, q_dim]      = [T, num_k_heads * k_head_dim]
        k    : [T, k_dim]      = [T, num_k_heads * k_head_dim]
        v    : [T, v_dim]      = [T, num_v_heads * v_head_dim]
        beta : [T, num_v_heads]
        a    : [T, num_v_heads]
        gate : [T, num_v_heads * v_head_dim]
        """
        T = x.shape[0]

        x_in = x.unsqueeze(0).transpose(1, 2)  # -> [1, conv_dim, T]
        if conv_state is None:
            # 从零起算：左侧补 K-1 个零当历史（正常 prefill）
            x_padded = F.pad(x_in, (self.conv_kernel - 1, 0))  # [1, conv_dim, T + K - 1]
            y = self.conv1d(x_padded)  # [1, conv_dim, T]
            new_conv_state = x_padded[:, :, -(self.conv_kernel - 1):]
        elif T > 1:
            # ★ verify / advance：T = γ+1 > 1 【且】有真实历史窗口。
            #   原来的判据是 `conv_state is None or T > 1`，会把这条也当成"从零起算"，
            #   即使传了 conv_state 也被忽略 —— 等于把历史当成零。
            #   不报错，state 因为衰减看着还差不多，但 logits 已经偏了。
            #   正确做法：用真实历史替代零填充，拼到 x 前面再卷。
            x_padded = torch.cat([conv_state, x_in], dim=-1)   # [1, conv_dim, T + K - 1]
            y = self.conv1d(x_padded)                          # 输出长度正好是 T
            new_conv_state = x_padded[:, :, -(self.conv_kernel - 1):]
        else:
            # decode 单步：长度=kernel 的滑动窗口递推
            x_window = torch.cat([conv_state, x_in], dim=-1)
            new_conv_state = x_window[:, :, 1:]
            y = (x_window * self.conv1d.weight.squeeze(1)).sum(dim=-1, keepdim=True)

        # ★ conv 之后跟 SiLU —— 官方走 causal_conv1d_fn(..., activation="silu")，
        #   激活融进了内核里，纯 PyTorch 复现时极易漏掉。漏了不报错、输出通顺，
        #   属最难查的一类静默算错。
        #
        # ★ new_conv_state 存的必须是【激活前】的原始 x（上面两条分支都取自 x_in，正确）：
        #   conv_state 是"下一步卷积的输入窗口"，卷积吃原始 x 而不是激活后的 y。
        #   存成 y 的话 decode 第二步就开始偏，且偏得很平滑，肉眼看不出来。
        y = F.silu(y)
        y = y.squeeze(0).transpose(0, 1)
        return y, new_conv_state

    # 注：Qwen3-Next 需要一个 _fix_qkvz_ba_ordering 把融合投影的 GQA 交错布局拆开。
    # Qwen3.5 用四个独立投影，没有交错，所以那个函数不需要了 ——
    # 官方 modular_qwen3_5.py 里同样把它改成 raise AttributeError。

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """接口同 Qwen3Attention。注意：本层【不写分页 KV】，只读写 recurrent/conv state。

        TODO：
          ctx = get_context()
          proj = self.in_proj(hidden_states); 切出 q,k,v,beta,a（reshape 成多 head）
          q,k,v = self._causal_conv(...)（各自或拼一起做）
          a = 衰减系数（A_log/dt_bias -> softplus/exp/sigmoid，按目标实现）
          if ctx.is_prefill:
              按 ctx.cu_seqlens_q 逐序列切开，各自 _chunked_forward(init_state=None)，
              把最终 state / conv_state 写回 ctx.linear_state[self.layer_idx]
          else:  # decode
              从 ctx.linear_state[self.layer_idx] 取本 batch 各序列的 state，
              _recurrent_step 一步，写回
          o = self.norm(o) （若是 gated norm，则 * silu(gate)）
          return self.out_proj(o.reshape(T, -1))
        """
        # TODO
        ctx = get_context()
        T, _ = hidden_states.shape

        # 四个独立投影，直接取。qkv 本身就是 [T, conv_dim]（q|k|v 连续），
        # 不需要拆开再拼回 —— 它正是 conv1d 要吃的那个布局。
        qkv = self.in_proj_qkv(hidden_states)   # [T, key_dim*2 + value_dim] = [T, conv_dim]
        gate = self.in_proj_z(hidden_states)    # [T, value_dim]，官方叫 z
        beta = self.in_proj_b(hidden_states)    # [T, num_v_heads]
        a = self.in_proj_a(hidden_states)       # [T, num_v_heads]

        beta = torch.sigmoid(beta)  # [T, num_v_heads]
        # ★ 衰减系数全程 fp32：官方注释写明 "If the model is loaded in fp16, without the
        #   .float() here, A might be -inf" —— exp(A_log) 在半精度下会溢出。
        #   官方是 g = -A_log.float().exp() * softplus(a.float() + dt_bias)，用时再 exp()；
        #   我们直接算出 exp(g)，等价（a 这里就是官方的 g.exp()）。
        dt = F.softplus(a.float() + self.dt_bias.float())      # [T, num_v_heads]
        g_log = -torch.exp(self.A_log.float()) * dt            # [T, num_v_heads]，官方的 g
        a = torch.exp(g_log)                                   # [T, num_v_heads]

        if ctx.is_prefill:
            o_out_list = []
            cu_seqlens = ctx.cu_seqlens_q
            num_seqs = len(cu_seqlens) - 1
            # verify / advance 走的是 prefill 代码路径，但语义是"在已有 state 上接着推"。
            # 普通 prefill 才从零起算（Qwen3.5 的前缀缓存已在 model_runner 关掉）。
            resume = getattr(ctx, "spec_phase", None) in ("verify", "advance")

            for i in range(num_seqs):
                start, end = cu_seqlens[i].item(), cu_seqlens[i + 1].item()
                seq_len = end - start

                # ① 切出单条序列
                qkv_i = qkv[start:end]
                beta_i = beta[start:end]
                g_i = g_log[start:end]
                a_i = a[start:end]
                gate_i = gate[start:end]

                row = ctx.seq_state_ids[i].item()
                state_buf = ctx.linear_state[self.layer_idx]["state"]
                conv_buf = ctx.linear_state[self.layer_idx]["conv"]

                if resume:
                    # ★ 必须 .clone()：_chunked_forward / _recurrent_scan 若原地改它，
                    #   就把 buffer 提前改了 —— 快照还没来得及 restore 就已被污染。
                    state = state_buf[row].unsqueeze(0).clone()
                    # ★ conv_state 也必须传：conv 是滑动窗口，同样不能从零起算。
                    #   漏了它 decode 第二步就开始偏，而且偏得很平滑、肉眼看不出来。
                    conv_in = conv_buf[row].unsqueeze(0)
                else:
                    # fp32：递推累乘累加，bf16 尾数不够（对齐官方）
                    state = torch.zeros(
                        1, self.num_v_heads, self.k_head_dim, self.v_head_dim,
                        device=hidden_states.device, dtype=torch.float32
                    )
                    conv_in = None

                qkv_conv_i, conv_state = self._causal_conv(qkv_i, conv_state=conv_in)

                # ③ Reshape 为多头结构
                q_i, k_i, v_i = qkv_conv_i.split([self.q_dim, self.k_dim, self.v_dim], dim=-1)
                q_i = q_i.view(seq_len, self.num_k_heads, self.k_head_dim)
                k_i = k_i.view(seq_len, self.num_k_heads, self.k_head_dim)
                v_i = v_i.view(seq_len, self.num_v_heads, self.v_head_dim)
                # gated delta rule：q/k 进递推前按 head_dim 做 L2 normalize
                # HF adds eps inside sqrt; F.normalize clamps the norm instead.
                q_i = _qk_l2norm(q_i)
                k_i = _qk_l2norm(k_i)

                # 两条路径接口相同，可直接互换 —— 这正是 chunk 版能被验证的前提。
                # chunk 版多传一个 g（log 域衰减），避免它内部 log(exp(g)) 绕一圈掉精度。
                if GDN_USE_CHUNK:
                    o, state = self._chunked_forward(
                        q_i, k_i, v_i, a_i, beta_i, state,
                        chunk_size=GDN_CHUNK_SIZE, g=g_i)
                else:
                    o, state = self._recurrent_scan(q_i, k_i, v_i, a_i, beta_i, state)

                state_buf[row] = state.squeeze(0)
                conv_buf[row] = conv_state.squeeze(0)

                # o 是 [seq_len, num_v_heads, v_head_dim]
                # （_recurrent_scan 内部用 cat 而非 stack —— _recurrent_step 返回的
                #   o_t 已带 batch 维 [1, H, D]，stack 会多出一维，
                #   后面 view(T, -1) 就会算出 T 倍宽的行、直接 shape 报错。）
                gate_i = gate_i.view(seq_len, self.num_v_heads, self.v_head_dim)
                # ★ gated RMSNorm 是 norm(o) * silu(gate)，不是 norm(o * silu(gate))
                o_normed = self.norm(o.to(hidden_states.dtype), gate_i)
                o_out_list.append(o_normed)

            o_all = torch.cat(o_out_list, dim=0)
            delta_h = self.out_proj(o_all.view(T, -1))
            return delta_h

        else:

            rows = ctx.seq_state_ids  # [T]
            all_state = ctx.linear_state[self.layer_idx]["state"][rows]
            all_conv_state = ctx.linear_state[self.layer_idx]["conv"][rows]
            o_list = []

            for i in range(T):
                qkv_i = qkv[i : i + 1]
                conv_state = all_conv_state[i].unsqueeze(0)
                qkv_conv, now_conv_state = self._causal_conv(qkv_i, conv_state)
                q, k, v = qkv_conv.split([self.q_dim, self.k_dim, self.v_dim], dim=-1)

                q = q.view(1, self.num_k_heads, self.k_head_dim)
                k = k.view(1, self.num_k_heads, self.k_head_dim)
                v = v.view(1, self.num_v_heads, self.v_head_dim)
                # gated delta rule：q/k 进递推前按 head_dim 做 L2 normalize
                q = _qk_l2norm(q)
                k = _qk_l2norm(k)

                now_state = all_state[i : i + 1]
                o, now_state = self._recurrent_step(
                    q,
                    k,
                    v,
                    a[i: i + 1],
                    beta[i: i + 1],
                    now_state,
                )
                gate_i = gate[i].view(1, self.num_v_heads, self.v_head_dim)
                # ★ gated RMSNorm 是 norm(o) * silu(gate)，不是 norm(o * silu(gate))
                o_normed = self.norm(o.to(hidden_states.dtype), gate_i)
                o_list.append(o_normed)

                row = ctx.seq_state_ids[i].item()
                ctx.linear_state[self.layer_idx]["state"][row] = now_state.squeeze(0)
                ctx.linear_state[self.layer_idx]["conv"][row] = now_conv_state.squeeze(0)

            o_all = torch.cat(o_list, dim=0)
            delta_h = self.out_proj(o_all.view(T, -1))
            return delta_h
