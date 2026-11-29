"""权重加载 —— 从 safetensors 加载，按 rank 拼/切合并参数。

合并层（QKVLinear / MergedColumnLinear）带 weight_loader，按 shard_id 把 HF 的分开权重
拼进合并参数；其余直接 copy_。

★ 匹配用【精确模块名】而不是子串（见 _split_param_name 的说明）：
  权重名的最后两段就是 `<模块名>.<weight|bias>`，拿模块名查 mapping 比 `hf_key in name`
  可靠得多。子串匹配有两个真实的坑：
    - `"gate_proj"` 会命中任何含这三个字的名字（含注意力门控）；
    - 想用 `"mlp.gate_proj"` 限定又会漏掉 MoE 专家
      （`mlp.experts.5.gate_proj.weight` 里 `mlp.` 和 `gate_proj` 中间隔了 `experts.5.`），
      256 个专家的 gate/up 会被整体跳过。
  精确匹配同时避开这两个坑。

★ 加载覆盖率断言：没被 checkpoint 覆盖到的参数是【未初始化显存】
  （ReplicatedLinear 用 torch.empty），输出会是 NaN 或垃圾且无任何线索。
  所以结尾必须 assert，把漏掉的参数名列出来。这是排查权重名不匹配的唯一抓手。
"""

from __future__ import annotations

import os
import glob

import torch
from safetensors import safe_open


# HF 权重名片段 -> (模型内合并参数名, shard_id) 的映射（Qwen3）
# key 是【模块名】（权重名去掉前缀和 .weight/.bias 后的那一段），精确匹配。
PACKED_MODULES_MAPPING = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
    # 注意：Qwen3 的 q/k/v_proj 不带 bias（attention_bias=false），只拼 weight；
    #       但多了 q_norm / k_norm 两个权重（直接同名 copy_，不走合并映射）
}


# ── Qwen3.5 专用映射（load_model 传 mapping=PACKED_MODULES_MAPPING_QWEN35 时用）──
# 与 Qwen3 相同：只有【全注意力层】的 q/k/v 和【MLP/专家】的 gate/up 走合并。
#
# 线性注意力层（GatedDeltaNet）的权重全部同名 copy_，不需要映射：
#   in_proj_qkv / in_proj_z / in_proj_b / in_proj_a / conv1d.weight / A_log / dt_bias /
#   norm.weight / out_proj —— Qwen3.5 用四个独立投影（Qwen3-Next 才是 in_proj_qkvz +
#   in_proj_ba 两个融合投影），我们的模块名与之同名，所以没有 shard 可拼。
#
# MoE：router 是 `mlp.gate.weight`，模块名 `gate` 不在本表里 -> 走同名加载，
#      对上 Qwen3MoeSparseMLP.gate。专家是 `mlp.experts.{e}.gate_proj/up_proj/down_proj`，
#      模块名 `gate_proj`/`up_proj` 命中本表、`down_proj` 走同名 —— 精确匹配下都对。
#
# ★ 若以后往本表加 key，别加 `"gate"` 这种短名 —— 会把 MoE router 误当 gate_up 的一段。
PACKED_MODULES_MAPPING_QWEN35 = dict(PACKED_MODULES_MAPPING)


# ── 权重名重写规则（按顺序应用，只替换一次）──
# Qwen3.5 是原生多模态，架构名 Qwen3_5ForConditionalGeneration，语言塔在
# `model.language_model.*` 下；我们只建了语言塔，模块名是 `model.*`，所以要削掉中间那层。
# shared_experts/shared_expert 是单复数的历史差异，两种都接受。
WEIGHT_NAME_REWRITES = (
    ("model.language_model.", "model."),
    ("shared_experts.", "shared_expert."),
)

# 纯文本推理不需要视觉塔，这些权重跳过（会进 skipped 列表，属正常）。
SKIP_PREFIXES = (
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "vision_tower.",
)

# MTP 头（投机解码用）。默认跳过 —— 不做投机解码时模型侧没建它，
# 不跳的话这些权重会找不到目标参数、静默进 skipped（能跑，但那份 print 会很长）。
# load_model(..., load_mtp=True) 时【不】跳过，交给正常匹配流程。
MTP_PREFIXES = ("mtp.", "model.mtp.")


# ══════════════════════════════════════════════════════════════════════════
# 融合 3D 专家权重（真实发布的 Qwen3.5-MoE checkpoint 用这个布局）
# ══════════════════════════════════════════════════════════════════════════
#
# ★ 同一份 checkpoint 里【两种布局并存】，loader 必须都认：
#     主干   model.language_model.layers.N.mlp.experts.gate_up_proj  [E, 2*inter, hidden]
#            model.language_model.layers.N.mlp.experts.down_proj     [E, hidden, inter]
#     MTP 头 mtp.layers.0.mlp.experts.{e}.gate_proj.weight           [inter, hidden]
#            mtp.layers.0.mlp.experts.{e}.up_proj.weight             [inter, hidden]
#            mtp.layers.0.mlp.experts.{e}.down_proj.weight           [hidden, inter]
#
# ★ 注意融合张量名【没有 .weight 后缀】—— 它是裸 nn.Parameter，不是 Module 的 weight。
#   所以 _split_param_name 切出的 suffix 是 "gate_up_proj" 而非 "weight"，
#   既进不了合并映射分支、也查不到同名参数 -> 会静默落进 skipped，
#   同时模型侧所有专家参数落进 missing。断言能抓到，但要看懂报的是这件事。
#
# ★ 曾有一条错误结论（QWEN35_REMAINING.md「MoE 未改一行代码就通了」那节）说
#   "checkpoint 里是逐专家存的、和我们的 ModuleList 正好一致"。那是拿
#   save_pretrained 出来的 tiny checkpoint 得出的 —— HF 存盘时会把 3D 拆散，
#   而官方发布的权重是融合的。教训：**tiny 模型 save_pretrained 的布局
#   不等于官方发布的布局**，两者都要 dump 过才算核实。
FUSED_EXPERT_NAMES = {
    # 融合张量名 -> 模型侧的目标模块名（None 表示同名）
    "gate_up_proj": "gate_up_proj",   # 已按 [gate; up] 拼好，拆两段各走一次 weight_loader
    "down_proj": "down_proj",         # 同名，直接过 weight_loader
    "gate_proj": "gate_up_proj",      # 万一某版本把两段分开融合存，走 shard 0
    "up_proj": "gate_up_proj",        # 同上，shard 1
}
_FUSED_SHARD_ID = {"gate_proj": 0, "up_proj": 1}

#: 融合 `gate_up_proj` 内部 2*inter 那一维的前半是 gate 还是 up。
#: ★ 从权重形状【看不出来】，这是本文件唯一一个未经 checkpoint 验证的假设。
#:   判据：拿 MTP 头（逐专家存）同层的 gate_proj/up_proj 与主干融合张量的两半比对，
#:   或直接跑一次前向看输出是否通顺 —— 反了不会报错，属静默算错。
#:   HF 融合脚本的惯例是 gate 在前，与 PACKED_MODULES_MAPPING 的 shard 0/1 一致。
FUSED_EXPERT_GATE_FIRST = True


def _rewrite_name(hf_name: str, load_mtp: bool = False) -> str | None:
    """把 HF 权重名映射到本项目的参数名。返回 None 表示该权重应跳过。

    load_mtp=False 时跳过 MTP 头的权重（模型侧没建它）。
    """
    for prefix in SKIP_PREFIXES:
        if hf_name.startswith(prefix):
            return None
    if not load_mtp:
        for prefix in MTP_PREFIXES:
            if hf_name.startswith(prefix):
                return None
    name = hf_name
    for src, dst in WEIGHT_NAME_REWRITES:
        if src in name:
            name = name.replace(src, dst, 1)
    # ★ MTP 头的属性名是 Qwen35ForCausalLM.mtp（顶层），而 checkpoint 里若写成
    #   model.mtp.* 就要削掉 model. 前缀。反向不需要处理（mtp.* 已经对上）。
    if load_mtp and name.startswith("model.mtp."):
        name = name[len("model."):]
    return name


def _split_param_name(name: str) -> tuple[str, str, str]:
    """把参数名切成 (前缀, 模块名, 后缀)。

    "model.layers.0.self_attn.q_proj.weight" -> ("model.layers.0.self_attn", "q_proj", "weight")
    "lm_head.weight"                         -> ("", "lm_head", "weight")
    """
    parts = name.rsplit(".", 2)
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return "", parts[0], parts[1]
    return "", "", parts[0]


def _load_fused_experts(fused: torch.Tensor, prefix: str, fused_name: str,
                        params: dict, modules: dict, loaded: set[str]) -> int:
    """把一个融合 3D 专家张量 fan-out 到 num_experts 个逐专家子模块。

    fused:      [num_experts, ...] 三维张量
    prefix:     以 `.experts` 结尾的前缀，如 `model.layers.47.mlp.experts`
    fused_name: "gate_up_proj" / "down_proj" / "gate_proj" / "up_proj"
    返回:       实际加载成功的专家参数个数（0 表示模型侧没有对应模块）

    ★ 逐专家切片后形状与逐专家布局【完全一致】，所以这里只做 fan-out，不做转置。
      形状不符会在 weight_loader 的 copy_ 里直接报错，不会静默。
    """
    target_module = FUSED_EXPERT_NAMES[fused_name]
    num_experts = fused.shape[0]
    n_loaded = 0

    for e in range(num_experts):
        param_name = f"{prefix}.{e}.{target_module}.weight"
        param = params.get(param_name)
        if param is None:
            # 模型侧没这个专家（比如只建了部分专家）—— 整个张量都没用上，交给调用方记 skipped
            continue
        module = modules[param_name.rsplit(".", 1)[0]]
        shard = fused[e]

        if fused_name == "gate_up_proj":
            # 融合张量的 2*inter 维已按 [gate; up] 拼好，而我们的 MergedColumnLinear
            # 期望【分两次】收 shard 0/1。直接整段 copy_ 也能对，但走 weight_loader
            # 才能在 TP 下正确按 rank 切（MergedColumnParallelLinear 的两段各自切）。
            half = shard.shape[0] // 2
            first, second = shard[:half], shard[half:]
            gate_part, up_part = (first, second) if FUSED_EXPERT_GATE_FIRST else (second, first)
            module.weight_loader(param, gate_part, 0)
            module.weight_loader(param, up_part, 1)
        elif fused_name in _FUSED_SHARD_ID:
            module.weight_loader(param, shard, _FUSED_SHARD_ID[fused_name])
        else:
            # down_proj：同名，可能有 weight_loader（ReplicatedLinear/RowParallelLinear）
            loader_fn = getattr(module, "weight_loader", None)
            if loader_fn is not None:
                loader_fn(param, shard)
            else:
                param.data.copy_(shard)

        loaded.add(param_name)
        n_loaded += 1

    return n_loaded


def load_model(model: torch.nn.Module, path: str, mapping: dict | None = None,
               load_mtp: bool = False) -> None:
    """把 path 下的 safetensors 权重加载进 model。

    mapping：合并权重映射表，key 是【模块名】。默认用 Qwen3 的 PACKED_MODULES_MAPPING；
             加载 Qwen3.5 时传 PACKED_MODULES_MAPPING_QWEN35。

    load_mtp：是否加载 MTP 头（投机解码）。必须与建模型时的 with_mtp 一致 ——
              模型建了但不加载 -> 覆盖率断言报 mtp.* 未加载（未初始化显存）；
              加载但没建 -> 那些权重静默进 skipped。两种都能被现有机制发现。

    tie_word_embeddings：绑定时 lm_head.weight 与 embed_tokens.weight 是同一个对象，
    named_parameters 只报先注册的那个名字（embed_tokens），所以 lm_head.weight 不在
    params 里。checkpoint 里若【有】独立的 lm_head.weight，它会进 skipped —— 这是正常的。
    """
    if mapping is None:
        mapping = PACKED_MODULES_MAPPING

    # 名字 -> Parameter / 名字 -> Module 两张表。
    # weight_loader 是 Module 的方法（QKVLinear/ReplicatedLinear...），不是 Parameter 的，
    # 所以要先按参数名定位到它所属的 Module，再调 module.weight_loader(param, ...)。
    params = dict(model.named_parameters())
    modules = dict(model.named_modules())

    # 覆盖率追踪：loaded 是"确实从 checkpoint 拷进去了"的参数名；
    # skipped 是"checkpoint 里有、但模型里用不上"的权重名（视觉塔/MTP/tie 的 lm_head）。
    loaded: set[str] = set()
    skipped: list[str] = []

    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    assert files, f"{path} 下没有找到 *.safetensors 文件"

    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for hf_name in f.keys():
                name = _rewrite_name(hf_name, load_mtp=load_mtp)
                if name is None:
                    skipped.append(hf_name)
                    continue

                prefix, module_name, suffix = _split_param_name(name)

                # 0) 融合 3D 专家权重：一个张量 fan-out 到 num_experts 个子模块。
                #    判据 = 【模块名恰好是 experts + 末段是融合张量名 + 3 维】。
                #    ★ 融合名没有 .weight 后缀，所以 rsplit(".", 2) 把 `experts` 切进了
                #      module_name、把融合张量名切进了 suffix：
                #        "...mlp.experts.gate_up_proj" -> ("...mlp", "experts", "gate_up_proj")
                #      而逐专家布局是
                #        "...experts.5.gate_proj.weight" -> ("...experts.5", "gate_proj", "weight")
                #      module_name 不是 `experts`，天然不会误入这里 —— 两种布局可共存。
                if module_name == "experts" and suffix in FUSED_EXPERT_NAMES:
                    fused = f.get_tensor(hf_name)
                    assert fused.dim() == 3, (
                        f"{hf_name} 看着是融合专家权重但不是 3 维"
                        f"（shape={tuple(fused.shape)}）—— 布局判据失效，请核对 checkpoint"
                    )
                    n_loaded = _load_fused_experts(
                        fused, f"{prefix}.{module_name}", suffix, params, modules, loaded,
                    )
                    if n_loaded == 0:
                        skipped.append(hf_name)
                    continue

                # 1) 精确查合并映射：只有 <模块名>.weight / <模块名>.bias 才有资格。
                #    A_log / dt_bias 这类直接挂在模块上的参数，suffix 不是 weight/bias，
                #    天然不会误入合并分支。
                entry = mapping.get(module_name) if suffix in ("weight", "bias") else None

                if entry is not None:
                    packed_name, shard_id = entry
                    # 精确重建目标参数名（不能用 str.replace —— 会把路径里其他同名片段也换掉）
                    param_name = f"{prefix}.{packed_name}.{suffix}" if prefix else f"{packed_name}.{suffix}"
                    param = params.get(param_name)
                    if param is None:
                        skipped.append(hf_name)
                        continue
                    module = modules[param_name.rsplit(".", 1)[0]]
                    # 合并层的 weight_loader 带 shard_id，把这一段拼进合并参数的对应区间
                    module.weight_loader(param, f.get_tensor(hf_name), shard_id)
                    loaded.add(param_name)
                    continue

                # 2) 同名加载（q_norm / k_norm / *_layernorm / o_proj / down_proj /
                #    embed_tokens / in_proj_qkv / conv1d / A_log / dt_bias ...）
                param = params.get(name)
                if param is None:
                    skipped.append(hf_name)
                    continue
                module = modules[name.rsplit(".", 1)[0]] if "." in name else model
                tensor = f.get_tensor(hf_name)
                loader_fn = getattr(module, "weight_loader", None)
                if loader_fn is not None:
                    loader_fn(param, tensor)
                else:
                    param.data.copy_(tensor)
                loaded.add(name)

    if skipped:
        mtp_note = "" if load_mtp else " / MTP 头"
        print(f"[nanovllm] checkpoint 里有 {len(skipped)} 个权重未被使用"
              f"（视觉塔{mtp_note} / tie 的 lm_head 属正常）：")
        for n in sorted(skipped)[:20]:
            print(f"    - {n}")
        if len(skipped) > 20:
            print(f"    ... 另有 {len(skipped) - 20} 个")

    missing = sorted(set(params) - loaded)
    assert not missing, (
        f"以下 {len(missing)} 个参数没有从 checkpoint 加载 —— 它们现在是【未初始化显存】"
        f"（ReplicatedLinear 用 torch.empty），forward 会输出 NaN 或垃圾。\n"
        f"通常是模块名和 HF 权重名对不上：核对 nanovllm/models/*.py 的属性名，"
        f"或往 loader.py 的 WEIGHT_NAME_REWRITES 里加一条重写规则。\n"
        + "\n".join(f"    - {n}" for n in missing[:40])
        + (f"\n    ... 另有 {len(missing) - 40} 个" if len(missing) > 40 else "")
    )
