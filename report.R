library(tidyverse)
library(caret)

telecom <- read.csv("telecom.csv", stringsAsFactors = FALSE)

telecom$TotalCharges <- as.numeric(telecom$TotalCharges)
telecom <- telecom[!is.na(telecom$TotalCharges), ]
colSums(is.na(telecom))

dim(telecom)
str(telecom)
summary(telecom)

telecom$Churn <- as.factor(telecom$Churn)
categorical_vars <- c("gender", "Partner", "Dependents",
                      "PhoneService", "MultipleLines",
                      "InternetService", "OnlineSecurity",
                      "OnlineBackup", "DeviceProtection",
                      "TechSupport", "StreamingTV",
                      "StreamingMovies", "Contract",
                      "PaperlessBilling", "PaymentMethod")

telecom[categorical_vars] <- lapply(telecom[categorical_vars], as.factor)

telecom$SeniorCitizen <- as.factor(telecom$SeniorCitizen)
colSums(is.na(telecom))

ggplot(telecom, aes(x = Churn)) +
  geom_bar(fill = "steelblue") +
  ggtitle("Distribution of Customer Churn") +
  theme_minimal()

numeric_vars <- c("tenure", "MonthlyCharges", "TotalCharges")

for (var in numeric_vars) {
  p <- ggplot(telecom, aes_string(x = "Churn", y = var, fill = "Churn")) +
    geom_boxplot() +
    ggtitle(paste(var, "by Churn")) +
    theme_minimal()
  print(p)
}

ggplot(telecom, aes(x = Contract, fill = Churn)) +
  geom_bar(position = "fill") +
  ggtitle("Churn rate by Contract Type") +
  ylab("Proportion") +
  theme_minimal()

ggplot(telecom, aes(x = InternetService, fill = Churn)) +
  geom_bar(position = "fill") +
  ggtitle("Churn rate by Internet Service") +
  ylab("Proportion") +
  theme_minimal()

ggplot(telecom, aes(x = PaymentMethod, fill = Churn)) +
  geom_bar(position = "fill") +
  ggtitle("Churn rate by Payment Method") +
  ylab("Proportion") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))


set.seed(123)

train_index <- createDataPartition(telecom$Churn, p = 0.8, list = FALSE)

train_data <- telecom[train_index, ]
test_data  <- telecom[-train_index, ]
train_data$Churn <- factor(train_data$Churn, levels = c("No", "Yes"))
test_data$Churn  <- factor(test_data$Churn,  levels = c("No", "Yes"))

cat("Train size:", nrow(train_data), "\n")
cat("Test size :", nrow(test_data), "\n")
cat("Train churn proportion:\n")
print(prop.table(table(train_data$Churn)))
cat("Test churn proportion:\n")
print(prop.table(table(test_data$Churn)))


log_model <- glm(Churn ~ ., data = train_data, family = binomial)

log_prob <- predict(log_model, newdata = test_data, type = "response")

log_pred <- ifelse(log_prob > 0.5, "Yes", "No")
log_pred <- factor(log_pred, levels = c("No", "Yes"))

cm_log <- confusionMatrix(
  data = log_pred,
  reference = test_data$Churn,
  positive = "Yes"
)

cat("\nLogistic Regression\n")
print(cm_log)

cat("\nLogistic Accuracy    :", cm_log$overall["Accuracy"], "\n")
cat("Logistic Sensitivity :", cm_log$byClass["Sensitivity"], "\n")
cat("Logistic Specificity :", cm_log$byClass["Specificity"], "\n")


library(rpart)
library(rpart.plot)

set.seed(123)
tree_model <- rpart(
  Churn ~ .,
  data = train_data,
  method = "class",
  control = rpart.control(cp = 0.001, minsplit = 20)
)

rpart.plot(tree_model, type = 2, extra = 104, fallen.leaves = TRUE)

tree_pred <- predict(tree_model, newdata = test_data, type = "class")
tree_pred <- factor(tree_pred, levels = c("No", "Yes"))

cm_tree <- confusionMatrix(
  data = tree_pred,
  reference = test_data$Churn,
  positive = "Yes"
)

cat("\n Decision Tree \n")
print(cm_tree)

cat("\nTree Accuracy    :", cm_tree$overall["Accuracy"], "\n")
cat("Tree Sensitivity :", cm_tree$byClass["Sensitivity"], "\n")
cat("Tree Specificity :", cm_tree$byClass["Specificity"], "\n")


library(randomForest)

set.seed(123)

ctrl_rf <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

rf_grid <- expand.grid(
  mtry = c(2, 3, 4, 5, 6, 7, 8)
)

rf_tuned <- train(
  Churn ~ .,
  data = train_data,
  method = "rf",
  metric = "ROC",
  trControl = ctrl_rf,
  tuneGrid = rf_grid,
  ntree = 300,
  importance = TRUE
)

cat("\n Tuned Random Forest \n")
print(rf_tuned)
cat("\nBest tuning parameters:\n")
print(rf_tuned$bestTune)

rf_pred <- predict(rf_tuned, newdata = test_data)
rf_pred <- factor(rf_pred, levels = c("No", "Yes"))

rf_prob <- predict(rf_tuned, newdata = test_data, type = "prob")[, "Yes"]


cm_rf <- confusionMatrix(
  data = rf_pred,
  reference = test_data$Churn,
  positive = "Yes"
)

print(cm_rf)

cat("\nRF Accuracy    :", cm_rf$overall["Accuracy"], "\n")
cat("RF Sensitivity :", cm_rf$byClass["Sensitivity"], "\n")
cat("RF Specificity :", cm_rf$byClass["Specificity"], "\n")


cat("\n Random Forest Variable Importance \n")
print(varImp(rf_tuned))

plot(varImp(rf_tuned), main = "Variable Importance - Tuned Random Forest")

library(pROC)

roc_log <- roc(
  response = test_data$Churn,
  predictor = log_prob,
  levels = c("No", "Yes"),
  direction = "<"
)

roc_rf <- roc(
  response = test_data$Churn,
  predictor = rf_prob,
  levels = c("No", "Yes"),
  direction = "<"
)

cat("\n= AUC Comparison \n")
cat("Logistic AUC      :", auc(roc_log), "\n")
cat("Random Forest AUC :", auc(roc_rf), "\n")

plot(roc_log, col = "blue", lwd = 2, main = "ROC Curve Comparison")
lines(roc_rf, col = "red", lwd = 2)
abline(a = 0, b = 1, lty = 2, col = "grey")

legend(
  "bottomright",
  legend = c(
    paste("Logistic AUC =", round(as.numeric(auc(roc_log)), 3)),
    paste("Random Forest AUC =", round(as.numeric(auc(roc_rf)), 3))
  ),
  col = c("blue", "red"),
  lwd = 2
)


model_results <- data.frame(
  Model = c("Logistic Regression", "Decision Tree", "Random Forest"),
  Accuracy = c(
    as.numeric(cm_log$overall["Accuracy"]),
    as.numeric(cm_tree$overall["Accuracy"]),
    as.numeric(cm_rf$overall["Accuracy"])
  ),
  Sensitivity = c(
    as.numeric(cm_log$byClass["Sensitivity"]),
    as.numeric(cm_tree$byClass["Sensitivity"]),
    as.numeric(cm_rf$byClass["Sensitivity"])
  ),
  Specificity = c(
    as.numeric(cm_log$byClass["Specificity"]),
    as.numeric(cm_tree$byClass["Specificity"]),
    as.numeric(cm_rf$byClass["Specificity"])
  )
)

cat("\n Model Comparison Table \n")
print(model_results)


threshold <- 0.3

log_pred_03 <- ifelse(log_prob > threshold, "Yes", "No")
log_pred_03 <- factor(log_pred_03, levels = c("No", "Yes"))

cm_log_03 <- confusionMatrix(
  data = log_pred_03,
  reference = test_data$Churn,
  positive = "Yes"
)

cat("\n Logistic Regression (Threshold = 0.3) \n")
print(cm_log_03)

cat("\nLogistic(0.3) Accuracy    :", cm_log_03$overall["Accuracy"], "\n")
cat("Logistic(0.3) Sensitivity :", cm_log_03$byClass["Sensitivity"], "\n")
cat("Logistic(0.3) Specificity :", cm_log_03$byClass["Specificity"], "\n")

plot(varImp(rf_tuned))