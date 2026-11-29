"""修正拒绝采样（Modified Rejection Sampling）—— 投机解码"无损"的数学地基。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
核心结论（面试直接问）：这个规则下，**输出分布与 target 模型精确相等**，
不是"用小模型近似大模型"。所以投机解码不掉点 —— 它只是把 target 的采样
重新组织了一遍，让一次前向能产出多个 token。

规则：draft 给候选 x̂_i 及其分布 q_i，target 给 p_i。逐位置 i = 0..γ-1：
    r ~ U(0,1)
    r < min(1, p_i(x̂_i) / q_i(x̂_i))  ->  接受 x̂_i，continue
    否则                              ->  从 norm(max(0, p_i - q_i)) 重采样，
                                          丢弃 i 之后所有候选，本轮结束
γ 个全接受 -> 额外用 p_γ 采一个 bonus token（这也是"一轮最多出 γ+1 个"的来源）

为什么残差分布是 max(0, p - q)：接受步已经"用掉"了 q 的一部分概率质量，
剩下没被覆盖到的正是 p 超出 q 的部分。归一化后采样，两步合起来的边际分布恰好是 p。
（要严格推导：P(输出 x) = q(x)·min(1, p/q) + (1 - Σmin(p,q))·norm(max(0,p-q))(x) = p(x)）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

本文件纯 torch、不依赖模型，可在 CPU 上单测（test_spec_decode.py 第 2、3 组）。
"""

from __future__ import annotations

import torch

#: 除零/归一化的下限。★ 不要 `from mpmath import eps` —— 那是个 mpf 对象，
#: 传给 Tensor.clamp(min=) 会 TypeError；而且它的量级（~2.2e-16）在 fp32 下已经
#: 落到非规格化区，起不到"兜住下溢"的作用。用 fp32 下有意义的常数。
eps = 1e-10


def accept_probs(p: torch.Tensor, q: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """算每个候选位置的接受概率 min(1, p(x̂)/q(x̂))。

    p:    [num_cand, vocab]  target 在各位置的概率分布
    q:    [num_cand, vocab]  draft 在各位置的概率分布
    cand: [num_cand]         draft 采出的候选 token id
    返回: [num_cand]         各位置的接受概率，∈ [0, 1]

    TODO：
      - 用 gather 取出候选 token 在 p / q 上的概率：
          p_x = p.gather(-1, cand.unsqueeze(-1)).squeeze(-1)
          q_x = q.gather(-1, cand.unsqueeze(-1)).squeeze(-1)
      - ratio = p_x / q_x.clamp(min=eps)     # q_x 可能极小，必须 clamp 防 inf/nan
      - return ratio.clamp(max=1.0)

    ★ 为什么要 clamp(min=eps)：draft 采出的 token 一定有 q_x > 0（是从 q 采的），
      但 fp16/bf16 下可能下溢成 0。除零得 inf，再 clamp(max=1) 变成 1.0 ——
      看起来"接受了"，实际是数值事故。用 eps 兜住，且 eps 要在 p/q 的 dtype 下有意义
      （建议先把 p/q 转 fp32 再算，见 verify_tokens 的注释）。
    """
    p_x = p.gather(-1, cand.unsqueeze(-1)).squeeze(-1)
    q_x = q.gather(-1, cand.unsqueeze(-1)).squeeze(-1)
    ratio = p_x / q_x.clamp(min=eps)  # q_x 可能极小，必须 clamp 防 inf/nan
    return ratio.clamp(max=1.0)


def resample_residual(p: torch.Tensor, q: torch.Tensor,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """从残差分布 norm(max(0, p - q)) 采一个 token（候选被拒时用）。

    p, q: [vocab] 单个位置的两个分布
    返回: 标量 tensor，采出的 token id

    TODO：
      - resid = (p - q).clamp(min=0)
      - s = resid.sum()
      - 若 s <= eps：退化处理 —— 从 p 直接采（见下面的 ★）
      - 否则 resid = resid / s，torch.multinomial(resid, 1)

    ★ s ≈ 0 的退化情形：意味着 p 被 q 完全覆盖（p ≤ q 处处成立）。
      理论上此时接受概率处处为 1、不该走到拒绝分支，但浮点误差下可能出现。
      退化成"从 p 采"是安全的（保持无损性），别 assert 崩掉 ——
      这类边界在长序列/低温度下真的会碰到。
    """
    probs =  (p - q).clamp(min=0)
    s = probs.sum()
    if s <= eps:
        # p 被 q 完全覆盖（理论上不该走到拒绝分支，浮点误差下会出现）。
        # 退化成从 p 采，保持无损性。
        probs = p

    token = torch.multinomial(
        probs,
        1,
        generator=generator,
    )
    # ★ 返回 0-dim 标量：调用方 tokens.append(...) 后要和 greedy 路径的
    #   argmax() 结果同型。multinomial 返回的是 [1]，squeeze 掉。
    return token.squeeze(0)

def verify_tokens(p_all: torch.Tensor, q_all: torch.Tensor, cand: torch.Tensor,
                  greedy: bool = False,
                  generator: torch.Generator | None = None) -> tuple[list[int], int]:
    """一轮 verify 的主逻辑：定出接受几个、以及本轮最终产出哪些 token。

    p_all: [gamma+1, vocab]  target 在 γ 个候选位置 + 1 个 bonus 位置的分布
                             （verify 一次前向就能拿到全部 γ+1 个位置的 logits）
    q_all: [gamma, vocab]    draft 在 γ 个候选位置的分布
    cand:  [gamma]           draft 的 γ 个候选 token
    greedy: True 走 argmax 比对路径（temperature==0）
    返回: (tokens, num_accepted)
        tokens        —— 本轮真正要写回序列的 token 列表，长度 1..γ+1
        num_accepted  —— 被接受的【草稿】token 数（不含重采样/bonus），用于统计 α

    TODO（采样路径）：
      probs = accept_probs(p_all[:gamma], q_all, cand)
      r = torch.rand(gamma, generator=generator, device=...)
      逐位置 i：
          若 r[i] < probs[i]: tokens.append(cand[i]); num_accepted += 1
          否则: tokens.append(resample_residual(p_all[i], q_all[i], generator)); break
      若全部接受（num_accepted == gamma）:
          bonus = 从 p_all[gamma] 采一个; tokens.append(bonus)
      return tokens, num_accepted

    TODO（greedy 路径，greedy=True）：
      逐位置 i：target_tok = p_all[i].argmax()
          若 target_tok == cand[i]: tokens.append(cand[i]); num_accepted += 1
          否则: tokens.append(target_tok); break        # 注意：用 target 的，不是 cand 的
      全接受则 tokens.append(p_all[gamma].argmax())
      ★ greedy 下第一处不等就必须截断 —— 因为后面的候选是基于"draft 的那条路径"
        算出来的，target 已经岔开了，之后的位置全部作废。

    ★ dtype：进来的 p/q 建议先 .float()。bf16 的 8 位尾数在做 p/q 比值和
      max(0, p-q) 归一化时误差可见，会让接受率系统性偏移 ——
      而接受率正是本项目要报的核心指标，偏了整组曲线就不可信。

    ★ 返回长度：tokens 长度 = num_accepted + 1（被拒时最后一个是重采样的，
      全接受时最后一个是 bonus）。这个不变式建议 assert 住 ——
      调 spec_step 时 token 数对不上会导致 KV 槽位错位，非常难查。
    """
    gamma = q_all.shape[0]
    assert p_all.shape[0] == gamma + 1, (
        f"p_all 应有 gamma+1={gamma + 1} 行（γ 个候选位置 + 1 个 bonus 位置），"
        f"实际 {p_all.shape[0]} 行"
    )

    # ★ 全程 fp32：bf16 的 8 位尾数在 p/q 比值和 max(0,p-q) 归一化上误差可见，
    #   会让接受率系统性偏移 —— 而接受率是本项目要报的核心指标。
    p_all = p_all.float()
    q_all = q_all.float()

    tokens: list[int] = []
    num_accepts = 0

    if greedy:
        # greedy 下 target 的分布是 one-hot，接受条件退化成"两边 argmax 相同"。
        # 不走拒绝采样（q 是 one-hot，p/q 要么除零要么恒等于 p(x̂)）。
        for i in range(gamma):
            target_token = p_all[i].argmax()
            if target_token.item() == int(cand[i]):
                tokens.append(int(cand[i]))
                num_accepts += 1
            else:
                # ★ 用 target 的 token，不是 cand 的；且第一处不等就必须截断——
                #   后面的候选是沿"draft 那条路径"算出来的，target 已经岔开，全部作废。
                tokens.append(target_token.item())
                break
    else:
        # ★ 只拿前 gamma 行和 q 比：p_all 有 gamma+1 行，最后一行是 bonus 位置。
        probs = accept_probs(p_all[:gamma], q_all, cand)
        r = torch.rand(gamma, generator=generator, device=p_all.device)
        for i in range(gamma):
            if r[i] < probs[i]:
                tokens.append(int(cand[i]))
                num_accepts += 1
            else:
                # 逐位置传单个分布（[vocab]），不是整个 2D
                now_token = resample_residual(p_all[i], q_all[i], generator)
                tokens.append(now_token.item())
                break

    # ★ 判据必须是 num_accepts == gamma，不能用 len(tokens) == gamma ——
    #   最后一个位置被拒时 len(tokens) 也等于 gamma（前 γ-1 个接受 + 1 个重采样），
    #   那时再补 bonus 就多吐一个 token，KV 槽位直接错位。
    if num_accepts == gamma:
        if greedy:
            tokens.append(p_all[gamma].argmax().item())
        else:
            tokens.append(torch.multinomial(
                p_all[gamma], num_samples=1, generator=generator,
            ).item())

    assert len(tokens) == num_accepts + 1, (
        f"不变式被破坏：len(tokens)={len(tokens)} != num_accepted+1={num_accepts + 1}。"
        "token 数对不上会导致 KV 槽位错位，症状是输出逐渐变乱。"
    )
    return tokens, num_accepts




