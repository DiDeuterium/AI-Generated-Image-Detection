# 论文审阅入口

- [英文论文 PDF](en/main.pdf) 是当前审阅版。[main.tex](en/main.tex) 是编译入口，正文按章节拆在 [en/sections](en/sections)。
- [代码与证据索引](REVIEW_EVIDENCE.md) 按论文小节列出各图表对应的实现和原始记录。
- [85.9% 锁定评估](../fqm/transfer241_20261210/protocol/test_results.json) 是与项目离线参考标签对照得到的结果。1,000 张图中判对 859 张，真实图像召回率为 89.2%，生成图像召回率为 82.6%，AUROC 为 0.912136。

在仓库根目录执行以下命令可重建英文 PDF。需要安装含所用 LaTeX 包的 TeX Live 和 latexmk。

    cd paper/en
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

中文稿与课程论文提纲供审阅对照。论文插图位于 [en/fig](en/fig)，生成提示词分别记录在[总览图](en/fig/method_overview_imagegen.prompt.md)和[图 2–6](en/fig/imagegen/prompts.md)。
