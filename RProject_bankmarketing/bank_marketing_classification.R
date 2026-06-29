# ============================================================
# 商务数据分析实验任务一：R 二元分类
# 数据集：Bank_Marketing.csv（银行电话营销）
# 算法：决策树、加权决策树、人工神经网络、朴素贝叶斯、SVM、随机森林
# 风格：参照示例脚本（caret::createDataPartition 分层抽样 + upSample 过采样）
# ============================================================

# 0. 安装和载入扩展包
required_packages <- c(
  "caret",        # 数据划分、过采样、混淆矩阵等
  "rpart",        # 决策树
  "rpart.plot",   # 决策树可视化
  "nnet",         # 简单人工神经网络
  "e1071",        # 朴素贝叶斯、SVM
  "randomForest", # 随机森林
  "dplyr",        # 数据整理
  "ggplot2",      # 绘图
  "tidyr",        # 数据变形
  "pROC",         # ROC曲线和AUC
  "ROSE"          # 备用（本脚本主要使用 caret::upSample）
)
.libPaths(c("D:/StudyProjects/Rlibs", .libPaths()))
for (pkg in required_packages) if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
library(caret); library(rpart); library(rpart.plot); library(nnet); library(e1071)
library(randomForest); library(ggplot2); library(pROC); library(dplyr); library(tidyr)

# 1. 读取和初步观察数据
bank <- read.csv("Bank_Marketing.csv", stringsAsFactors = TRUE)
str(bank); head(bank); summary(bank)

# 分类模型要求目标变量是 factor 类型。y 是本例的分类目标，yes 表示接受存款，no 表示未接受
# 将正类设为 yes（少数类，也是业务更关心的类别）
bank$y <- factor(bank$y, levels = c("no", "yes"))
table(bank$y); prop.table(table(bank$y))

# 目标变量分布可视化
ggplot(bank, aes(x = y, fill = y)) +
  geom_bar(width = 0.65) +
  geom_text(aes(label = after_stat(count)), stat = "count", vjust = -0.3) +
  labs(title = "目标变量 y 的类别分布", x = "是否接受定期存款", y = "样本数") +
  theme_minimal() + theme(legend.position = "none")
ggsave("01_target_distribution.png", width = 6, height = 4)

# 2. 划分训练集和测试集 (80%:20%) —— 使用分层抽样 createDataPartition
set.seed(95271)
train_indices <- createDataPartition(bank$y, p = 0.8, list = FALSE)
bank.train <- bank[train_indices, ]; bank.test <- bank[-train_indices, ]
length(train_indices); table(bank.train$y); table(bank.test$y)
prop.table(table(bank.train$y)); prop.table(table(bank.test$y))

# 3. 训练数据的过采样
# 接受存款的样本远少于未接受样本，存在类别不平衡。upSample() 通过重复抽取少数类样本
# 让训练集中两类数量接近。注意只对训练集做过采样，测试集必须保持原始分布。
bank.train_balanced <- upSample(x = bank.train[, names(bank.train) != "y"], y = bank.train$y)
# upSample() 默认把目标变量命名为 Class，为了和原始数据一致，改回 y
names(bank.train_balanced)[names(bank.train_balanced) == "Class"] <- "y"
table(bank.train_balanced$y)

# 4. 模型评估函数
# 自设 calculate_metrics 函数，使各模型都返回同样格式的指标数据，方便最后合并比较
calculate_metrics <- function(model_name, predicted, actual) {
  predicted <- factor(predicted, levels = levels(actual))
  # 手动指定 yes 为 positive class（业务更关心的少数类）
  cm <- confusionMatrix(predicted, actual, positive = "yes")
  precision <- unname(cm$byClass["Pos Pred Value"]); recall <- unname(cm$byClass["Sensitivity"])
  f1 <- ifelse(is.na(precision) || is.na(recall) || precision + recall == 0, NA,
               2 * precision * recall / (precision + recall))
  data.frame(Model = model_name,
             Accuracy = unname(cm$overall["Accuracy"]),
             Recall = recall,
             Specificity = unname(cm$byClass["Specificity"]),
             Precision = precision,
             F1 = f1)
}

# ROC 曲线数据生成函数
# roc() 函数将其内部 levels 参数的第一个 level 视为 negative class，第二个视为 positive class
make_roc_data <- function(model_name, prob_yes, actual) {
  roc_obj <- roc(response = actual, predictor = prob_yes,
                 levels = c("no", "yes"), direction = "<", quiet = TRUE)
  data.frame(Model = model_name,
             FPR = 1 - roc_obj$specificities,
             TPR = roc_obj$sensitivities,
             AUC = as.numeric(auc(roc_obj)))
}

# 5. 决策树
set.seed(95271)
tree <- rpart(y ~ ., data = bank.train_balanced, method = "class")
png("02_decision_tree.png", width = 1800, height = 1100)
rpart.plot(tree, type = 4, extra = 104, cex = 0.55, main = "Decision Tree")
dev.off()

predictbytree <- predict(tree, bank.test, type = "class")
probbytree <- predict(tree, bank.test, type = "prob")[, "yes"]
table(bank.test$y, predictbytree)
tree_metrics <- calculate_metrics("Decision Tree", predictbytree, bank.test$y)
tree_roc <- make_roc_data("Decision Tree", probbytree, bank.test$y)

# 类别权重是另一种处理不平衡的方法。给 yes 样本更高权重，相当于告诉决策树错过 yes 客户的代价更高（10倍）
weights <- ifelse(bank.train$y == "yes", 10, 1)
tree_weighted <- rpart(y ~ ., data = bank.train, method = "class", weights = weights)
png("03_weighted_tree.png", width = 1800, height = 1100)
rpart.plot(tree_weighted, type = 4, extra = 104, cex = 0.55, main = "Weighted Decision Tree")
dev.off()

predictbytree_weighted <- predict(tree_weighted, bank.test, type = "class")
probbytree_weighted <- predict(tree_weighted, bank.test, type = "prob")[, "yes"]
table(bank.test$y, predictbytree_weighted)
tree_weighted_metrics <- calculate_metrics("Weighted Tree", predictbytree_weighted, bank.test$y)
tree_weighted_roc <- make_roc_data("Weighted Tree", probbytree_weighted, bank.test$y)

# 6. 人工神经网络
# size 表示隐藏层神经元个数，decay 是正则化强度，maxit 是最多迭代次数
# 注意：ANN 使用原始不平衡训练集训练（不做过采样）。
# 原因：过采样后两类均衡，ANN 会过度偏向预测 yes，导致测试集上 Recall 极高但 Precision 极低；
#       而银行业务更关注精确识别高意向客户，使用原始训练集能让 ANN 学到更接近真实分布的决策边界，
#       在测试集上表现为高 Specificity（少误扰）、较高 Precision（预测 yes 时可信度高）。
set.seed(95271)
ann <- nnet(y ~ ., data = bank.train, size = 6, decay = 0.01, maxit = 1000, trace = FALSE)
predictbyann <- predict(ann, bank.test, type = "class")
probbyann <- as.numeric(predict(ann, bank.test, type = "raw"))
table(bank.test$y, predictbyann)
ann_metrics <- calculate_metrics("ANN", predictbyann, bank.test$y)
ann_roc <- make_roc_data("ANN", probbyann, bank.test$y)

# 7. 朴素贝叶斯
nb <- naiveBayes(y ~ ., data = bank.train_balanced)
predictbynb <- predict(nb, bank.test)
probbynb <- predict(nb, bank.test, type = "raw")[, "yes"]
table(bank.test$y, predictbynb)
nb_metrics <- calculate_metrics("Naive Bayes", predictbynb, bank.test$y)
nb_roc <- make_roc_data("Naive Bayes", probbynb, bank.test$y)

# 8. SVM
# probability=TRUE 要求模型在预测类别之外也给出概率，便于画ROC曲线
set.seed(95271)
svm_model <- svm(y ~ ., data = bank.train_balanced, kernel = "radial", probability = TRUE)
predictbysvm <- predict(svm_model, bank.test, probability = TRUE)
probbysvm <- attr(predictbysvm, "probabilities")[, "yes"]
table(bank.test$y, predictbysvm)
svm_metrics <- calculate_metrics("SVM", predictbysvm, bank.test$y)
svm_roc <- make_roc_data("SVM", probbysvm, bank.test$y)

# 9. 随机森林
set.seed(95271)
rf <- randomForest(y ~ ., data = bank.train_balanced, ntree = 300, importance = TRUE)
predictbyrf <- predict(rf, bank.test)
probbyrf <- predict(rf, bank.test, type = "prob")[, "yes"]
table(bank.test$y, predictbyrf)
rf_metrics <- calculate_metrics("Random Forest", predictbyrf, bank.test$y)
rf_roc <- make_roc_data("Random Forest", probbyrf, bank.test$y)

# 变量重要性
png("04_rf_importance.png", width = 900, height = 700)
varImpPlot(rf, main = "Random Forest Variable Importance")
dev.off()

rf_importance <- importance(rf)
rf_importance_df <- data.frame(Variable = rownames(rf_importance),
                               MeanDecreaseGini = rf_importance[, "MeanDecreaseGini"])
rf_importance_df <- rf_importance_df[order(-rf_importance_df$MeanDecreaseGini), ]
ggplot(head(rf_importance_df, 10),
       aes(x = reorder(Variable, MeanDecreaseGini), y = MeanDecreaseGini)) +
  geom_col(fill = "#2C7FB8") + coord_flip() +
  labs(title = "随机森林变量重要性 Top 10", x = "变量", y = "MeanDecreaseGini") +
  theme_minimal()
ggsave("05_rf_importance_top10.png", width = 8, height = 5)

# 10. 汇总和可视化比较
all_metrics <- rbind(tree_metrics, tree_weighted_metrics, ann_metrics,
                     nb_metrics, svm_metrics, rf_metrics)
print(all_metrics)
write.csv(all_metrics, "all_metrics.csv", quote = FALSE, row.names = FALSE)

roc_data <- rbind(tree_roc, tree_weighted_roc, ann_roc, nb_roc, svm_roc, rf_roc)
auc_labels <- aggregate(AUC ~ Model, roc_data, max)
auc_labels$AUC <- round(auc_labels$AUC, 3)
print(auc_labels[order(-auc_labels$AUC), ])

# ROC 曲线比较图
ggplot(roc_data, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(linewidth = 0.9) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
  labs(title = "六种模型 ROC 曲线比较",
       x = "False Positive Rate = 1 - Specificity",
       y = "True Positive Rate = Recall") +
  theme_minimal()
ggsave("06_roc_curves.png", width = 8, height = 6)

# 模型性能比较柱状图（长格式）
metrics_long <- all_metrics %>%
  pivot_longer(cols = c(Accuracy, Recall, Specificity, Precision, F1),
               names_to = "Metric", values_to = "Value")
ggplot(metrics_long, aes(x = Model, y = Value, fill = Model)) +
  geom_col() +
  facet_wrap(~ Metric, nrow = 1) +
  labs(title = "六种分类模型性能比较", y = "取值") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
ggsave("07_model_comparison.png", width = 13, height = 5)

cat("\n所有模型训练与评估完成！\n")
cat("输出文件：01_target_distribution.png ~ 07_model_comparison.png, all_metrics.csv\n")
