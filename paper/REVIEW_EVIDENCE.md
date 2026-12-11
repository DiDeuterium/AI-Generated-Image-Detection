# 代码与实验记录

## §3.1 像素统计与表 1

- [原始统计输出](../fqm/transfer73_20261205/presentation_pixel_stats_8216.out) 记录训练真图、训练生成图、测试真图、测试生成图的锐度、奇偶列亮度差比和 8 像素边界亮度差比，含第 25 百分位数、中位数和第 75 百分位数。[逐图指标实现](../fqm/audit_distribution_gap.py) 可对照指标计算。
- 固定划分的本地清单位于 fqm/transfer21_20261128/protocol/manifest.csv。[数据核验记录](../fqm/transfer21_20261128/protocol/data_checks.json) 记录 6,400 张训练图及 800/400/400 张选择、校准、复核图。[评估代码](../fqm/augmentation_ablation/experiment.py) 核验划分和测试标识。表 1 是整图描述统计，网络图块统计见 §3.3。

## §3.2 数据增强

- [常规增强](../fqm/transfer56_20261205/experiment.py) 包含 PairedTraining、group_side、chain、legacy_parameters 和 process_legacy。[消融配置](../fqm/network_ablation/experiment.py) 记录常规增强概率及 JPEG 质量范围。[裁块实现](../fqm/transfer21_20261128/experiment.py) 包含随机翻转、训练裁块和推理网格。
- 本地分组映射 dataset-new/train_mapping.csv、[尺寸分布审计](../fqm/transfer45_20261204/diagnose_gap.json) 和[历史实验说明](../fqm/transfer47_20261204/RESULT.md) 对应中间尺寸区间的依据。区间设计参考了基准的测试图像尺寸审计。
- [专用模型训练](../fqm/transfer151_20261209/experiment.py) 每批 16 对使用 13 对常规增强、3 对共享中间尺寸和 JPEG 质量，并加入跨处理排序。[训练流程素材](../fqm/transfer151_20261209/augmentation_flow_main_and_specialist.svg) 可对照原流程图。

## §3.3 网络结构与三个模型

- [现用 CNN 主干](../fqm/transfer126_20261209/experiment.py) 定义五个原尺度残差块和四个池化阶段。[模型基础实现](../fqm/transfer21_20261128/model.py)、[亮度周期](../fqm/transfer21_20261128/grid_statistics.py) 和[色度统计](../fqm/transfer21_20261128/texture_statistics.py) 对应图块特征和局部证据分支。[网络图素材](../fqm/transfer73_20261205/network_architecture_landscape.svg) 和[延迟下采样示意](../fqm/transfer73_20261205/delayed_downsampling_slide11.svg) 为原始对照。
- [主模型的整图排序](../fqm/transfer134_20261209/experiment.py) 和[图块排序](../fqm/transfer144_20261209/experiment.py) 是三个成员的训练基础。[平均权重与 BatchNorm 重算](../fqm/transfer121_20261209/experiment.py) 在[主模型实验](../fqm/transfer136_20261209/experiment.py) 中用于第 17–24 轮，平均权重的本地路径为 fqm/transfer136_20261209/protocol/average.pt，[锁定记录](../fqm/transfer136_20261209/protocol/lock.json) 提供其哈希与阈值。
- [专用模型锁定记录](../fqm/transfer151_20261209/protocol/cross_processing_patch_ranking/lock.json) 和[独立结果](../fqm/transfer151_20261209/protocol/cross_processing_patch_ranking/results.json) 对应 77.9%。[频率关系辅助模型实现](../fqm/transfer194_20261210/experiment.py)、[锁定记录](../fqm/transfer194_20261210/protocol/local_bispectral_phase/lock.json) 和[独立结果](../fqm/transfer194_20261210/protocol/local_bispectral_phase/results.json) 对应 83.5%。

## §3.4–4.1 推理、选轮与校准

- [打分与选轮](../fqm/transfer56_20261205/experiment.py)、[开发视图与校准配置](../fqm/augmentation_ablation/experiment.py)、[跨视图阈值校准](../fqm/transfer21_20261128/experiment.py) 分别对应 3×3 选轮、4×4 测试、象限打分和最差平衡准确率校准。
- [模型加载器](../fqm/transfer147_20261209/experiment.py) 的 models 函数读取主模型和历史图块排序检查点。后者是加载器依赖，最终使用的三个对象由[整图门控](../fqm/transfer156_20261209/experiment.py)和[最终融合](../fqm/transfer241_20261210/experiment.py)确定。
- [整图门控](../fqm/transfer156_20261209/experiment.py) 使用[强处理视图](../fqm/transfer150_20261209/diagnostic.py)、[像素处理统计](../fqm/transfer117_20261209/experiment.py)、两模型分数和主模型象限分数标准差。门控系数和阈值见[锁定记录](../fqm/transfer156_20261209/protocol/lock.json)。
- [最终融合](../fqm/transfer241_20261210/experiment.py) 对每个象限采用 55%／20%／25% 的模型混合；象限间权重由局部统计和分数差决定。[额外处理视图](../fqm/transfer184_20261210/experiment.py)、[最终方案](../fqm/transfer241_20261210/protocol/plan.json)、[锁定参数](../fqm/transfer241_20261210/protocol/lock.json)、[开发复核](../fqm/transfer241_20261210/protocol/review.json) 和[测试开始记录](../fqm/transfer241_20261210/protocol/test_evaluation_started.json) 给出评估顺序。锁定阈值为 0.7354957957562109。
- [整图融合素材](../fqm/transfer241_20261210/inference_image_level_fusion.svg) 和[象限修正素材](../fqm/transfer241_20261210/inference_quadrant_reweighting.svg) 已归档。逐图分数和提交文件在运行环境的 fqm/transfer241_20261210/protocol/test_scores.csv 与 fqm/submissions/submission_transfer241_0859.csv。提交顺序沿用 dataset-new/sample_submission.csv。

## §4.2–4.4 消融与最终结果

| 论文结果 | 直接证据 |
| --- | --- |
| 表 2，数据增强消融 | [代码](../fqm/transfer264_20261211/experiment.py)、[作业脚本](../fqm/transfer264_20261211/job.sbatch) 和[六组记录](../fqm/transfer264_20261211/protocol)。准确率依次为 84.4%、77.3%、75.3%、78.4%、77.2%、77.9%。 |
| 表 3，网络结构消融 | [代码](../fqm/transfer265_20261211/experiment.py)、[作业脚本](../fqm/transfer265_20261211/job.sbatch) 和[五组记录](../fqm/transfer265_20261211/protocol)。准确率依次为 84.5%、74.9%、79.8%、79.3%、79.5%。 |
| 表 4，两阶段融合 | [主模型 rank_quadrant](../fqm/transfer136_20261209/protocol/test_results.json)、[整图融合](../fqm/transfer156_20261209/protocol/test_results.json)、[完整方案](../fqm/transfer241_20261210/protocol/test_results.json)。在各自锁定阈值下，准确率为 84.5%、85.2%、85.9%。 |

表 2 的 84.4% 使用单轮权重和 16 块联合打分，表 3、表 4 的 84.5% 使用权重平均和四象限打分，两者的训练损失也有区别。表 3 关闭两类统计一行的 81.2% 是真实图像召回率。表 4 中主模型和完整方案的 AUROC 分别为 0.9193 和 0.9121。

## 审核与复跑

从[最终结果](../fqm/transfer241_20261210/protocol/test_results.json)和[锁定记录](../fqm/transfer241_20261210/protocol/lock.json)开始复核。用逐图分数和锁定阈值可重建提交文件；与测试参考标签联接后可重新计算准确率、两类召回率和 AUROC。这里的 85.9% 是项目离线参考口径。

三个模型的最终检查点、主模型第 17–24 轮检查点、加载器所需的历史图块排序检查点、完整图像集和离线参考标签均保存在运行环境。参考文件和模板的 SHA-256 记录在 [data_checks.json](../fqm/transfer21_20261128/protocol/data_checks.json)。复跑需要这些数据、PyTorch、NumPy、SciPy、scikit-learn 和 Pillow，原始作业使用 conda 环境 CV 和 CUDA。请使用单独的工作目录保存新运行的产物，原始评估入口会创建计划和锁定文件。
