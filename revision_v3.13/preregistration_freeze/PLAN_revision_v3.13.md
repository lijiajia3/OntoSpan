# Access-2026-53226 返修总方案与执行计划（PLAN v3.13 最终冻结版）

> 本计划与 [03_OSF_预注册文档_PREREG_v3.md](03_OSF_预注册文档_PREREG_v3.md) 及 **24 份冻结哈希文件** 100% 对齐。  
> **设计原则（v3.13）**：严格聚焦 R1/R2/R3 全部实质性要求，保留全部有科学价值且对照无混杂的核心验证，打通 Stage 4 ↔ Stage 2 (`explicit_onto` / Algorithm 1) 完整逻辑闭环，实现 Stage 1 择优与 Stage 2 确认性推断种子严格互斥（`201..203` vs `1..24`）、内置 `SignedGAT` 独立解析单测、双基线能力门控与注册配置/内容摘要硬校验，不堆砌无关冗余实验。  
> 硬件锁定单台 **RTX 4070 Laptop GPU (8 GB, 严格 `fp32`, `--batch-size 8 --accum 1`)** + Stage 4 CPU（~4 分钟），全 4 阶段总耗时**预计 ~30–36 小时（约 1.4 天）**。

---

## 一、已完成：本地审计、医疗数据溯源修复与 v3.13 封板 ✅

1. **医疗金标准溯源修复**：查实旧 `v16/medical` 混入 3,000 条未标注 `CMeEE-V2_test.json`（及 15 条跨集重复），已通过 `build_cmeee_v2_gold.py` 从官方金标准 `train+dev` 重建零泄露的 **`15,000 / 2,500 / 2,500`** 主划分（旧划分仅留作 `--legacy-data-dir` 复现 32.9 历史兼容检查）。
2. **精准对照与全链路防伪门控**：
   - 全部正式实验使用严格隔离种子（Stage 1 Full-CMeEE：`1..3`，Stage 1 低资源 `dev` 择优：**互斥种子 `201..203`**，Stages 2–4：`1..12` / `1..24`），彻底剔除冻结前诊断用过的 `seed=42` 与 `101..104`；
   - `explicit` 对照 `none`（Stage 1 锁定的 head LR：`2e-5` 或 `1e-4`），`implicit` 对照 `none_lrtype1e3`（`lr_type=1e-3`），全量闭环亦同步配齐 `none_lrtype1e3`，100% 消除学习率混杂；
   - `tcm`/`medical` 去边对照统一用 `anchors_only_no_me`（保全部锚点与 `is-a` 正边，仅删 ME 负边）；`law` 精确写明删/翻本体 3 条边（含 1 条有标注活边）；
   - `stage1_lock_decision.py` 无偏择优（直接在 `{Rung 4, Rung 5a, Rung 5b}` 中选未舍入平均 `dev_F1` 最高者），对全部候选、三大锚点及 6 个低资源 dev 变体逐种子核验 `COMPLETE.json`（含数据内容摘要、`result.json` 摘要、固定编码器 revision、非 stub）+ `dev R > 0` + 未舍入 `dev_F1 >= 50.0` 绝对底线；Stage 2/3 能力门控同时核验 `none` 与 `none_lrtype1e3` 两条 LR 配对基线；
   - `exp2` 零额外 GPU 成本同步输出 `law:600` 与 `law:180` **未稀释的 ME-pair F1（`{犯罪嫌疑人, 受害人}`，`law:600` 神谕上限 `+3.72`）**、**双向混淆数差值 `live_me_confusion`（span 计数单位，清除全部 5 个 F1-TOST 字段）**、**真实 MacBERT 质心余弦 `test_span_centroids`** 和 **去重切片 `test_dedup_raw`（同步排除 train+dev 精确重叠）**。
3. **生产代码正对照与独立 `SignedGAT` 算子单测（直接回应 R1 小点 3 & R3.5）**：
   - `exp3_synth_positive_control.py` 实例化生产 `legacy.OntoSpan` + `calibrated_engine`，**如实披露**受控覆写 `freeze_span_proj=True`（旁路 `span_proj` 末端 `GELU` 避免其 `-0.17` 下界压缩反跖对称性）及 `gnn_depth=1, lmax=1, lr=5e-2, lam=0.3`；
   - 非前瞻种子 `101..104` CPU 开发检验已证实：在 `antipodal | free_Wbi`（9 对比 Holm 族）下，生产 `implicit_real`（`+14.51` 至 `+17.52` ME-F1，4/4 全胜）与生产 `explicit_onto_real`（`SignedGAT + L_onto`，`+15.32` 至 `+19.01` ME-F1，4/4 全胜）均获大幅 ME 特异增益（证明打分器、符号拉普拉斯及联合流水线端到端检出能力）；同时内置 **<0.01 秒确定性解析单测**独立验证 `legacy.SignedGAT` 负邻居减法分支实现无误及其在孤立 2 节点纯负边分量上的分量级规范不变性（$W \mapsto -W$）！

---

## 二、四阶段执行顺序（预计总耗时 ~30–36 小时，约 1.4 天）

1. **Stage 1（~12–14.5h）**：干净 `CMeEE-V2` 归因阶梯（Rung 0–5b）+ 旧 `v16` 32.9 兼容复现 + 同划分三大锚点（`GlobalPointer / Biaffine / BERT-CRF`，全量种子 `1, 2, 3`）+ 低资源 `none` dev 检查（**互斥种子 `201, 202, 203`**，~9–11h）→ 无偏锁定 & H1 门控 → 全量干净 `CMeEE-V2` & 全量 `CAIL` 3 种子 LR 配对闭环（`none / none_lrtype1e3 / implicit / explicit`，~3–3.5h）。
2. **Stage 4（~4 分钟，Stage 1 GO 后即跑）**：生产代码 `OntoSpan` 12 种子正对照与显式算子机制检验（`antipodal | free_Wbi` 主正对照要求 `implicit_real` 与 `explicit_onto_real` 同时通过 + 纯 `explicit_real` + `identity_Wbi` + `dense_k4`）。
3. **Stage 2（~14.5–17.5h，732 jobs）**：MacBERT **4 主核心格（624 jobs，构成 $m=8$ 主 Holm 族）**（`law:600` 核心 8 臂满 24 种子 + 7 附加臂各 12 种子含 Algorithm 1 联合版 `explicit_onto / explicit_onto_removed / explicit_onto_flipped` = 276 jobs + `med:180` 96 + `med:600` 132 + `tcm:600` 120）+ **1 次要更低资源活体 ME 压力测试格（108 jobs，不进主 Holm 族）**（`law:180`，12 种子 × 9 臂），含任务适配 `sgcn`（旧 3-seed `SiGAT` 归入补充材料）、低资源 `GlobalPointer` 锚点、`law` $\lambda\in\{0.01, 0.1, 1.0\}$ 敏感性（R3.23）、`explicit_anchors / explicit_anchors_removed`（R3.1 + H4 独立 TOST）及未稀释 `law:600 / law:180` ME-pair F1。
4. **Stage 3（~4h，180 jobs）**：第二编码器 `Chinese-RoBERTa-wwm-ext`（rev `5c58d0b8...`）复现 2 个主标题核心格（`law:600` + `medical:600`，12 新鲜种子 `1..12`）。

---

## 三、论文重构与逐点回复（严格按 PREREG §6.1 证据强度写）

1. **标题与定位（R1.4, R3.16）**：校准后的低资源中文 NER 实证边界研究。
2. **核心叙事闭环（R1.1–R1.5, R3.1–R3.6）**：
   - 如实披露旧医疗划分未标注测试集溯源与干净 `CMeEE-V2` 校准归因（对标同划分 SOTA 锚点 + CBLUE `60.7` 背景）；
   - 前置核心 4 格（及次要 `law:180` 压力测试格）总 F1、未稀释 ME-pair F1 与双向混淆计数、80% 名义 MDE 与 TOST 界；
   - 用**生产代码正对照（反跖特征下 `implicit` 与 `SignedGAT+L_onto` 均获大幅 ME 特异增益；纯 `SignedGAT` 受孤立负边规范不变性约束）vs 真实数据四层结构诊断（低混淆天花板 + Transformer/`GELU` 正向锥体几何与 $W_{\text{bi}}$ 吸收非共线弱排斥 + 孤立负边 `SignedGAT` 规范不变性 + 同父类粒度稀疏 `0–3` 句）**形成严密闭环。
3. **细节清零与 R3 其余条目全映射（R2.1–2.2, R3.9–R3.23）**：
   - 原 3-seed VI-H 至 VI-L（含 `SiGAT`）迁至 Supplement 并按 R1-S2 将 60 句 `BERT-CRF (0.009)` / `W2NER (0.000)` 明确标注为未收敛失败运行；修正 Fig. 2 / Table 1 / Eq. (9)/(11) 与 Algorithm 1 对齐公开代码 / `rewired` 措辞 / 开源协议 / 旧 `$2/2^{10}$` 与新 `$2/2^{12}$` / 页脚 `VOLUME 4, 2016`；用干净 `data_v33` 重算 R3.3 覆盖率表与 R1.2 双集长度表；补齐 R3.10/14/17/19/20/22 文本与流程图映射；
   - R3 推荐 10 篇文献依据 AE 指令逐篇客观核查相关性（仅引用真正相关文献，不盲目凑数），并在 Response Letter 附逐篇 DOI 筛选表；交付标准投稿四件套。
