
# 商务数据分析实验：银行电话营销客户响应预测（R 二元分类）

基于某银行电话营销真实数据集（30,487 条记录），使用 R 语言构建六种分类模型，预测客户是否会接受定期存款推销，并对模型性能进行评估与比较，最终给出电销业务优化建议。

## 问题背景

银行通过电话推销定期存款产品，但响应率仅约 12.66%，存在明显的类别不平衡。本项目通过机器学习模型对客户购买意向进行预测评分，辅助银行优化电销资源分配、提升转化率、降低获客成本。

## 数据集

`Bank_Marketing.csv`：某银行电话营销数据，共 30,487 条记录，21 个字段，涵盖：

- 客户信息（age、job、marital、education 等）
- 营销联系信息（contact、month、duration、campaign 等）
- 历史联系信息（pdays、previous、poutcome）
- 社会经济背景（emp.var.rate、cons.price.idx、euribor3m、nr.employed）
- 目标变量 y（yes / no）

## 技术方案

- **数据划分**：`caret::createDataPartition` 按 80:20 分层抽样，保证训练/测试集类别比例一致
- **类别不平衡处理**：`caret::upSample` 过采样（决策树/朴素贝叶斯/SVM/随机森林）+ 类别权重（加权决策树）；ANN 使用原始训练集以获得高精确率
- **六种分类算法**：决策树（CART）、加权决策树、人工神经网络（nnet）、朴素贝叶斯、SVM（RBF 核）、随机森林
- **评估指标**：Accuracy、Recall、Specificity、Precision、F1、AUC + ROC 曲线

## 模型性能（测试集）

| 模型 | Accuracy | Recall | Specificity | Precision | F1 | AUC |
|------|----------|--------|-------------|-----------|------|------|
| Random Forest | 0.8948 | 0.7224 | 0.9198 | 0.5661 | 0.6348 | 0.940 |
| ANN | 0.9021 | 0.5681 | 0.9504 | 0.6239 | 0.5947 | 0.939 |
| SVM | 0.8499 | 0.9066 | 0.8417 | 0.4533 | 0.6044 | 0.933 |
| Decision Tree | 0.8199 | 0.8949 | 0.8090 | 0.4042 | 0.5569 | 0.893 |
| Weighted Tree | 0.7695 | 0.9728 | 0.7401 | 0.3515 | 0.5164 | 0.881 |
| Naive Bayes | 0.8071 | 0.7406 | 0.8167 | 0.3691 | 0.4927 | 0.860 |

**结论**：随机森林综合最优（F1/AUC 最高）；ANN 准确率最高且误扰最少，适合精准营销；加权决策树召回率最高，适合激进获客。

## 文件结构

```
.
├── Bank_Marketing.csv            # 数据集
├── bank_marketing_classification.R  # 主脚本（数据预处理 + 六模型训练评估）
├── 实验报告.docx                  # 完整实验报告（含图与分析，无代码）
├── all_metrics.csv               # 各模型性能指标汇总
├── 01_target_distribution.png    # 目标变量分布图
├── 02_decision_tree.png          # 决策树可视化
├── 03_weighted_tree.png          # 加权决策树可视化
├── 04_rf_importance.png          # 随机森林变量重要性
├── 05_rf_importance_top10.png    # 变量重要性 Top 10 柱状图
├── 06_roc_curves.png             # 六模型 ROC 曲线比较
├── 07_model_comparison.png       # 模型性能比较柱状图
├── README.md
└── .gitignore
```

## 运行环境

- R >= 4.0
- 依赖包：`caret`、`rpart`、`rpart.plot`、`nnet`、`e1071`、`randomForest`、`pROC`、`ggplot2`、`dplyr`、`tidyr`

## 运行方式

```r
# 1. 安装依赖
install.packages(c("caret","rpart","rpart.plot","nnet","e1071",
                   "randomForest","pROC","ggplot2","dplyr","tidyr"))

# 2. 将 Bank_Marketing.csv 放入工作目录，执行主脚本
source("bank_marketing_classification.R")
```

脚本会自动完成数据加载、预处理、六模型训练评估，并输出 7 张图片和 `all_metrics.csv`。

## 关键发现

- 通话时长（duration）、上次营销结果（poutcome）、宏观经济指标（nr.employed、euribor3m）是预测客户接受存款的核心变量
- 上次营销成功的客户本次接受概率显著更高，是优先回访对象
- 不同业务目标应选择不同模型：减误扰用 ANN，不漏客用加权决策树，综合平衡用随机森林
