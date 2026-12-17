# EL-MLFFs 脚本清单

仓库共 174 个脚本：59 个 Python、115 个 Shell。下面按功能分组。

## 一、核心库 `el-mlffs/`

被其他脚本 `import`，不直接运行。

| 文件 | 作用 |
|---|---|
| `torch_base_models.py` | 7 种基模型实现（DP / NEP / MTP / SOAP / SchNet / PaiNN / MACE）及 `BASE_MODEL_REGISTRY` |
| `torch_ensemble_models.py` | 集成元模型：`ConservativeEnergyMixer`、`DirectForceFittingEnsemble`、`BaseModelStack` |
| `torch_data.py` | 数据集加载（ExtXYZ / OC20 LMDB）与图构建 |
| `torch_workflow.py` | 训练流程辅助，如 `unique_atomic_numbers` |
| `train_distributed.py` | 分布式训练工具 |
| `training_utils.py` | 通用 `train` / `evaluate` / `evaluate_new` |
| `dataset.py` | 旧版数据集（PBC 距离、边构建） |
| `gnn_model.py` | 旧版 GNN 模型 |
| `prepare_data.py` | 旧版数据预处理 |
| `main_stream.py` | 旧版随机划分集成训练入口 |
| `test_all.py` | 批量评测 checkpoint 并导出 CSV |

## 二、训练脚本

| 脚本 | 说明 |
|---|---|
| `train_one_base_model.py` | 自动调 batch size，训练单个基模型到目标步数 |
| `train_oc20_base_multigpu.py` | OC20 基模型多卡训练 |
| `train_conservative_meta_with_bases.py` | 保守型元模型训练（加载已有基模型 checkpoint） |
| `train_direct_meta_with_bases.py` | 直接拟合型元模型训练 |
| `train_lsm_conserv.py` | LSM-Conserv：单个大保守模型（非集成基线） |
| `train_lsm_direct.py` | LSM-Direct：单个大 GAT 模型（非集成基线） |

## 三、评测脚本

| 脚本 | 说明 |
|---|---|
| `eval_avg_baseline.py` | AVG 基线（等权平均） |
| `eval_lwa_baseline.py` | LWA 基线（可学习加权平均） |
| `eval_lnc_baseline.py` | LNC 基线（MLP 元模型） |
| `eval_direct_combo_metrics.py` | 直接型 combo checkpoint 评测与可视化 |
| `eval_oc20_base_ood_subset.py` | OC20 基模型在 OOD 子集上评测 |
| `eval_oc20_conserv_meta_subset.py` | OC20 保守型元模型在同样 OOD 子集上评测 |
| `benchmark_speed.py` | 推理速度与显存基准（无需训练） |
| `test_peptide_model_contribution.py` | 多肽体系基模型贡献度分析 |

## 四、分析脚本

| 脚本 | 说明 |
|---|---|
| `analyze_conservative_model_contribution.py` | 基于梯度的保守型集成基模型贡献分析 |
| `analyze_oc20_force_uncertainty_vs_conserv_error.py` | OC20 力不确定性与保守性误差关系 |
| `compute_base_variant_correlation_21.py` | 21 个基模型变体间力误差的 Pearson 相关矩阵 |

## 五、绘图脚本

| 脚本 | 输出 |
|---|---|
| `plot_mae.py` | 甲醇/多肽 MAE 对比 |
| `plot_ensemble_size_vs_accuracy.py` | 集成规模 vs 精度 |
| `plot_combo_size_accuracy_like_reference.py` | 参照风格的规模-精度曲线 |
| `plot_conservative_combo_si_style.py` | SI 风格组合评测热图 |
| `plot_base_variant_correlation_grouped.py` | 分组 21×21 相关性热图 |
| `plot_diversity_replacement_effect.py` | 多样性替换效应散点图 |
| `plot_direct_vs_conservative_contribution.py` | 直接型 vs 保守型贡献对比 |
| `plot_oc20_uncertainty_vs_error_clean.py` | OC20 不确定性-误差图 |
| `plot_oc20_id_ood_uncertainty_single_panel.py` | ID/OOD 单面板不确定性图 |
| `plot_speed_breakdown.py` | 推理耗时分解堆叠柱状图 |
| `compose_paper_figure_grid.py` | 拼合论文多面板图 |

## 六、数据处理 `scripts/`

| 脚本 | 说明 |
|---|---|
| `download_oc20_s2ef.py` | 下载 OC20 S2EF 训练/验证集并解压 |
| `prepare_oc20_s2ef_for_elmlffs.py` | 将 OC20 原始数据整理为训练可用格式 |
| `preprocess_oc20_s2ef_lmdb.py` | 预处理为 LMDB 分片 |
| `relax_peptide_base_models.py` | 多肽结构松弛（基模型） |
| `run_peptide_base_nve.py` | 多肽基模型 NVE 分子动力学 |
| `run_peptide_conservative_meta_nve.py` | 多肽保守型元模型 NVE 动力学 |
| `plot_amino_acid_nve.py` | 氨基酸 NVE 轨迹绘图 |
| `plot_force_error_distribution.py` | 力误差 parity 与分箱分布图 |
| `run_peptide_base_nve_7gpu.sh` | 7 卡并行跑基模型 NVE |

## 七、辅助脚本

| 脚本 | 说明 |
|---|---|
| `download_artifacts.py` | 下载预训练 checkpoint 与数据集（含 MD5 校验） |
| `extend.py` | 合成 AR(1) 序列，用于 1 ns 稳定性验证 |
| `merge_oc20_conserv_meta_ood_parts.py` | 合并 OC20 保守型元模型 OOD 分片结果 |
| `merge_oc20_conserv_meta_val_id_parts.py` | 合并 val_id 分片结果 |

## 八、批量提交脚本生成器

这些脚本**不训练**，只生成下游 `.sh` 与 manifest。

| 生成器 | 产出目录 |
|---|---|
| `generate_oc20_base_model_scripts.py` | `oc20_base_model_scripts/`（7 个基模型） |
| `generate_base_model_variant_scripts.py` | `base_model_variant_submit_scripts/` |
| `generate_base_model_variant_numeric_scripts.py` | `base_model_variant_numeric_scripts/` |
| `generate_conservative_combo_submit_scripts.py` | `conservative_combo_submit_scripts/` |
| `generate_conservative_combo_batch_submit_scripts.py` | `conservative_combo_batch_submit_scripts_30/` |
| `generate_conservative_combo_batch_submit_scripts_15.py` | `conservative_combo_batch_submit_scripts_15/` |
| `generate_direct_combo_submit_scripts.py` | `direct_combo_submit_scripts/` |
| `generate_direct_combo_batch_submit_scripts.py` | `direct_combo_batch_submit_scripts_30/` |

## 九、Shell 脚本

### 顶层运行脚本

| 脚本 | 说明 |
|---|---|
| `run_base_models_8gpu_50ksteps.sh` | 8 卡训练全部基模型 50k 步 |
| `run_conservative_meta_8gpu.sh` / `_4gpu.sh` | 保守型元模型训练（8 卡 / 4 卡） |
| `run_all_direct_experiments.sh` | 直接型集成全部实验总控 |
| `run_ablation_experiments.sh` | 消融实验总控（按 phase 划分） |

### 批量提交目录（由生成器产出）

| 目录 | 数量 | 内容 |
|---|---|---|
| `conservative_combo_batch_submit_scripts_15/` | 15 | 保守型组合，每批 5 任务 × 2 组 GPU |
| `conservative_combo_batch_submit_scripts_30/` | 30 | 保守型组合，1–30 号组合 |
| `direct_combo_batch_submit_scripts_30/` | 30 | 直接型组合，1–30 号组合 |
| `oc20_base_model_scripts/` | 7 | OC20 各基模型训练脚本 + manifest |

每个目录都带 `batch_manifest.csv` / `task_manifest.csv` 记录任务编号、模型组合与 checkpoint 路径。

### 专项训练目录

| 目录 | 内容 |
|---|---|
| `nve_cutoff_safe_training_scripts/` | NVE 截断安全版重训：7 个基模型 + 1 个保守型元模型，含 `_common.sh` 与串行/并行总控 |
| `peptide_dft_training_scripts/` | 多肽 DFT 数据训练：7 个基模型 + 保守型/直接型元模型，含 `_common.sh` |
| `old_data_connected_training_scripts/` | 旧数据 connected 模式训练 |

## 典型工作流

```
1. download_artifacts.py              下载 checkpoint 与数据
2. run_base_models_8gpu_50ksteps.sh   训练 7 个基模型
3. train_conservative_meta_with_bases.py   训练保守型元模型
   或 train_direct_meta_with_bases.py      训练直接型元模型
4. eval_*.py                          评测基线与元模型
5. analyze_*.py / plot_*.py           分析与出图
```

## 备注

- 本仓库脚本内的注释与 docstring 已全部清理，代码逻辑未作任何改动。
- 清理保留了所有功能性 `#`：shebang、shell 的 `${#array[@]}`、`<<<` here-string、heredoc 内容。
