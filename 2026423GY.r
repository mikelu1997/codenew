# =================================================================================================
#  complete_machine_learning_pipeline.R
#  =================================================================================================
#  TITLE: End‑to‑End Machine Learning Pipeline for Intraoperative Hypotension Prediction
#  AUTHOR: Generated for academic use
#  DESCRIPTION: Comprehensive pipeline including data ingestion, EDA, feature engineering,
#               multiple ML models, hyperparameter tuning, ensemble, evaluation, interpretability,
#               unsupervised learning, and automated reporting.
#  REQUIREMENTS: R >= 4.0, packages as listed.
#  USAGE: Set data file and column names, then run the entire script.
# =================================================================================================

# =================================================================================================
# SECTION 0: Initial Setup and Package Management
# =================================================================================================

cat("\n============================================================\n")
cat("Starting Intraoperative Hypotension Prediction Pipeline\n")
cat("============================================================\n\n")

# ---- 0.1 Define function to install and load packages automatically ----
safe_load <- function(pkg) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

# ---- 0.2 List of required packages (comprehensive) ----
required_packages <- c(
  "tidyverse", "data.table", "lubridate", "stringr", "zoo", "imputeTS",
  "ggplot2", "gridExtra", "cowplot", "patchwork", "ggpubr", "RColorBrewer",
  "viridis", "scales", "corrplot", "pheatmap", "GGally",
  "caret", "recipes", "rsample", "glmnet", "pls",
  "randomForest", "xgboost", "e1071", "neuralnet", "keras", "rpart", "rpart.plot",
  "lightgbm", "catboost", "kernlab", "nnet", "gbm",
  "stacks", "tidymodels", "bonsai", "rules",
  "pROC", "PRROC", "DescTools", "MLmetrics", "cvms", "yardstick",
  "shapviz", "fastshap", "iml", "DALEX", "DALEXtra", "vip", "pdp",
  "FactoMineR", "factoextra", "cluster", "dbscan",
  "timetk", "tidymodels", "modeltime",
  "rmarkdown", "knitr", "flextable", "officer"
)

cat("Loading required packages...\n")
for (p in required_packages) {
  safe_load(p)
  cat(".")
}
cat("\nAll packages loaded.\n\n")

# ---- 0.3 Global settings ----
options(scipen = 999, digits = 4)
set.seed(2025)
theme_set(theme_minimal(base_size = 12))

output_dir <- "output"
sub_dirs <- c("figures", "tables", "models", "reports", "data")
for (d in sub_dirs) {
  dir.create(file.path(output_dir, d), recursive = TRUE, showWarnings = FALSE)
}

theme_publication <- function(base_size = 12) {
  theme_minimal(base_size = base_size) %+replace%
    theme(
      plot.title = element_text(hjust = 0.5, face = "bold", size = rel(1.2)),
      plot.subtitle = element_text(hjust = 0.5, size = rel(0.9)),
      axis.title = element_text(face = "bold"),
      axis.text = element_text(size = rel(0.9)),
      legend.position = "bottom",
      legend.title = element_text(face = "bold"),
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey90", color = NA),
      strip.text = element_text(face = "bold")
    )
}
theme_set(theme_publication())

# =================================================================================================
# SECTION 1: Data Ingestion and Initial Validation
# =================================================================================================

# ---- 1.1 User input: specify data file and column definitions ----
# *** USER MUST MODIFY THESE LINES ACCORDING TO THEIR DATA ***
data_file <- "my_data.csv"            # Path to data file (CSV or RDS)
outcome_col <- "outcome"              # Name of binary outcome column (0/1)
id_col <- "patient_id"                # Name of patient ID column (optional, may be NULL)
time_col <- "surgery_date"            # Name of date/time column (optional)
predictor_cols <- NULL                # If NULL, all columns except outcome and ID are used as predictors
# ** END USER INPUT **

# ---- 1.2 Read data with error handling ----
read_data <- function(file, file_type = NULL) {
  if (is.null(file_type)) {
    ext <- tolower(tools::file_ext(file))
  } else {
    ext <- tolower(file_type)
  }
  if (ext == "csv") {
    df <- read.csv(file, stringsAsFactors = FALSE, na.strings = c("", "NA", "NaN"))
  } else if (ext == "rds") {
    df <- readRDS(file)
  } else {
    stop("Unsupported file format. Please provide CSV or RDS.")
  }
  return(df)
}

if (!file.exists(data_file)) {
  stop(paste("Data file not found:", data_file,
             "\nPlease place your data file in the working directory and update 'data_file'."))
}
original_data <- read_data(data_file)
cat("Data loaded. Dimensions:", nrow(original_data), "rows,", ncol(original_data), "columns\n\n")

# ---- 1.3 Basic data validation ----
if (!outcome_col %in% colnames(original_data)) {
  stop(paste("Outcome column '", outcome_col, "' not found in data.", sep = ""))
}
original_data[[outcome_col]] <- as.numeric(original_data[[outcome_col]] == 1)
if (length(unique(na.omit(original_data[[outcome_col]]))) != 2) {
  stop("Outcome column must have exactly two distinct values (0 and 1).")
}

original_data <- original_data[!is.na(original_data[[outcome_col]]), ]

if (is.null(predictor_cols)) {
  exclude <- c(outcome_col, id_col, time_col)
  predictor_cols <- setdiff(colnames(original_data), exclude)
}
predictor_cols <- predictor_cols[predictor_cols %in% colnames(original_data)]
cat("Number of predictor columns:", length(predictor_cols), "\n")

# ---- 1.4 Create a copy for analysis ----
analysis_data <- original_data[, c(predictor_cols, outcome_col)]
cat("Analysis data dimensions:", dim(analysis_data), "\n")

# =================================================================================================
# SECTION 2: Exploratory Data Analysis (EDA) and Quality Report
# =================================================================================================

# ---- 2.1 Function to generate automatic EDA report ----
generate_eda_report <- function(df, outcome, output_folder) {
  sink(file.path(output_folder, "eda_summary.txt"))
  cat("=====================================\n")
  cat("EXPLORATORY DATA ANALYSIS REPORT\n")
  cat("=====================================\n\n")
  cat("Data dimensions:", nrow(df), "rows,", ncol(df), "columns\n\n")
  
  missing_counts <- colSums(is.na(df))
  missing_pct <- 100 * missing_counts / nrow(df)
  missing_table <- data.frame(Column = names(missing_counts),
                              Missing_Count = missing_counts,
                              Missing_Percent = round(missing_pct, 2))
  missing_table <- missing_table[missing_table$Missing_Count > 0, ]
  if (nrow(missing_table) > 0) {
    cat("Missing values:\n")
    print(missing_table)
  } else {
    cat("No missing values detected.\n")
  }
  cat("\n")
  
  outcome_tab <- table(df[[outcome]])
  cat("Outcome distribution:\n")
  print(outcome_tab)
  cat("\nProportion of positive events:", mean(df[[outcome]], na.rm = TRUE), "\n\n")
  
  numeric_cols <- names(which(sapply(df, is.numeric)))
  numeric_cols <- setdiff(numeric_cols, outcome)
  if (length(numeric_cols) > 0) {
    cat("Summary of numeric predictors:\n")
    print(summary(df[, numeric_cols]))
  }
  
  cat_cols <- names(which(sapply(df, is.factor)))
  if (length(cat_cols) > 0) {
    cat("\nCategorical predictors:\n")
    for (col in cat_cols) {
      cat("\n", col, ":\n")
      print(table(df[[col]], useNA = "ifany"))
    }
  }
  sink()
}

generate_eda_report(analysis_data, outcome_col, file.path(output_dir, "reports"))

# ---- 2.2 Visualizations for EDA ----
p_outcome <- ggplot(analysis_data, aes(x = factor(.data[[outcome_col]]), fill = factor(.data[[outcome_col]]))) +
  geom_bar() +
  scale_fill_manual(values = c("#2E86AB", "#A23B72")) +
  labs(x = "Hypotension (0=No, 1=Yes)", y = "Count", title = "Outcome Distribution") +
  theme(legend.position = "none")
ggsave(file.path(output_dir, "figures", "outcome_distribution.pdf"), p_outcome, width = 5, height = 4, device = cairo_pdf)

numeric_df <- analysis_data[, sapply(analysis_data, is.numeric)]
numeric_df <- numeric_df[, !names(numeric_df) %in% outcome_col]
if (ncol(numeric_df) >= 2) {
  cor_matrix <- cor(numeric_df, use = "pairwise.complete.obs")
  corrplot::corrplot(cor_matrix, method = "color", type = "upper", tl.col = "black",
                     tl.cex = 0.8, title = "Correlation Matrix", mar = c(0,0,2,0))
  dev.copy2pdf(file = file.path(output_dir, "figures", "correlation_matrix.pdf"), width = 8, height = 8)
  dev.off()
}

for (col in names(numeric_df)[1:min(6, length(numeric_df))]) {
  p_box <- ggplot(analysis_data, aes(x = factor(.data[[outcome_col]]), y = .data[[col]], fill = factor(.data[[outcome_col]]))) +
    geom_boxplot() +
    scale_fill_manual(values = c("#2E86AB", "#A23B72")) +
    labs(x = "Hypotension", y = col, title = paste("Boxplot of", col)) +
    theme(legend.position = "none")
  ggsave(file.path(output_dir, "figures", paste0("boxplot_", col, ".pdf")), p_box, width = 5, height = 4, device = cairo_pdf)
}

# =================================================================================================
# SECTION 3: Data Preprocessing and Feature Engineering
# =================================================================================================

# ---- 3.1 Handle missing values ----
preprocess_data <- function(df, outcome_col) {
  df_proc <- df
  numeric_cols <- names(which(sapply(df_proc, is.numeric)))
  numeric_cols <- setdiff(numeric_cols, outcome_col)
  for (col in numeric_cols) {
    if (any(is.na(df_proc[[col]]))) {
      med_val <- median(df_proc[[col]], na.rm = TRUE)
      df_proc[[col]][is.na(df_proc[[col]])] <- med_val
    }
  }
  cat_cols <- names(which(sapply(df_proc, is.factor)))
  for (col in cat_cols) {
    if (any(is.na(df_proc[[col]]))) {
      mode_val <- names(sort(table(df_proc[[col]], useNA = "no"), decreasing = TRUE))[1]
      df_proc[[col]][is.na(df_proc[[col]])] <- mode_val
    }
  }
  return(df_proc)
}

cleaned_data <- preprocess_data(analysis_data, outcome_col)
cat("Missing values imputed.\n")

# ---- 3.2 Feature engineering: create derived features ----
create_derived_features <- function(df, outcome_col) {
  df_new <- df
  if (all(c("MAP_trend", "PPV") %in% colnames(df_new))) {
    df_new$MAP_PPV_interact <- df_new$MAP_trend * df_new$PPV
  }
  if ("MAP_trend" %in% colnames(df_new)) {
    df_new$MAP_trend_sq <- df_new$MAP_trend^2
    df_new$MAP_trend_cube <- df_new$MAP_trend^3
  }
  if (all(c("propofol_conc", "remifentanil_conc") %in% colnames(df_new))) {
    df_new$prop_rem_ratio <- df_new$propofol_conc / (df_new$remifentanil_conc + 0.01)
  }
  if ("age" %in% colnames(df_new)) {
    df_new$age_group <- cut(df_new$age, breaks = c(0, 50, 65, 75, 120),
                            labels = c("<50", "50-64", "65-74", "≥75"))
  }
  if ("bmi" %in% colnames(df_new)) {
    df_new$bmi_cat <- cut(df_new$bmi, breaks = c(0, 18.5, 25, 30, 50),
                          labels = c("Underweight", "Normal", "Overweight", "Obese"))
  }
  return(df_new)
}

enhanced_data <- create_derived_features(cleaned_data, outcome_col)
cat("Derived features added. New dimension:", ncol(enhanced_data), "\n")

# ---- 3.3 Time‑series feature extraction (if time column exists) ----
if (!is.null(time_col) && time_col %in% colnames(original_data)) {
  cat("Time column detected. Extracting temporal features...\n")
  if (lubridate::is.Date(original_data[[time_col]])) {
    enhanced_data$year <- lubridate::year(original_data[[time_col]])
    enhanced_data$month <- lubridate::month(original_data[[time_col]])
    enhanced_data$day_of_week <- lubridate::wday(original_data[[time_col]])
  }
}

# ---- 3.4 Identify final feature matrix and outcome ----
final_predictors <- setdiff(colnames(enhanced_data), outcome_col)
X <- enhanced_data[, final_predictors]
y <- enhanced_data[[outcome_col]]

dummies <- caret::dummyVars(~ ., data = X, fullRank = TRUE)
X_encoded <- predict(dummies, newdata = X)
X_encoded <- as.data.frame(X_encoded)
cat("Encoded feature matrix dimensions:", dim(X_encoded), "\n")

# =================================================================================================
# SECTION 4: Data Splitting (Train/Validation/Test)
# =================================================================================================
set.seed(2025)
split <- rsample::initial_split(X_encoded, prop = 0.7, strata = y)
train_idx <- rsample::training(split)$row_index
test_idx <- rsample::testing(split)$row_index
y_train <- y[train_idx]
y_test <- y[test_idx]

val_split <- rsample::initial_split(rsample::training(split), prop = 0.8, strata = y_train)
X_train_final <- rsample::training(val_split)
X_val <- rsample::testing(val_split)
y_train_final <- y_train[rsample::training(val_split)$row_index]
y_val <- y_train[rsample::testing(val_split)$row_index]

cat("Final training set size:", length(y_train_final), "\n")
cat("Validation set size:", length(y_val), "\n")
cat("Test set size:", length(y_test), "\n")

# =================================================================================================
# SECTION 5: Baseline Model and Hyperparameter Tuning
# =================================================================================================

ctrl <- trainControl(method = "cv", number = 5, classProbs = TRUE, summaryFunction = twoClassSummary)
train_data_caret <- cbind(outcome = factor(y_train_final, levels = c(0,1), labels = c("No", "Yes")),
                          X_train_final)

lr_model <- train(outcome ~ ., data = train_data_caret, method = "glm", family = "binomial",
                  trControl = ctrl, metric = "ROC")
cat("Logistic Regression completed. AUC (CV):", round(max(lr_model$results$ROC), 3), "\n")

alpha_grid <- expand.grid(alpha = seq(0, 1, by = 0.1), lambda = seq(0.001, 0.1, length = 20))
glmnet_model <- train(outcome ~ ., data = train_data_caret, method = "glmnet",
                      tuneGrid = alpha_grid, trControl = ctrl, metric = "ROC")
best_alpha <- glmnet_model$bestTune$alpha
best_lambda <- glmnet_model$bestTune$lambda
cat("Best glmnet alpha:", best_alpha, "lambda:", best_lambda, "\n")

rf_grid <- expand.grid(mtry = seq(2, min(20, ncol(X_train_final)), by = 2))
rf_model <- train(outcome ~ ., data = train_data_caret, method = "rf",
                  tuneGrid = rf_grid, trControl = ctrl, metric = "ROC", ntree = 500)
cat("Random Forest completed. Best mtry:", rf_model$bestTune$mtry, "\n")

xgb_grid <- expand.grid(
  nrounds = 100,
  max_depth = c(3, 6, 9),
  eta = c(0.01, 0.05, 0.1),
  gamma = 0,
  colsample_bytree = 0.8,
  min_child_weight = 1,
  subsample = 0.8
)
xgb_model <- train(outcome ~ ., data = train_data_caret, method = "xgbTree",
                   tuneGrid = xgb_grid, trControl = ctrl, metric = "ROC", verbosity = 0)
cat("XGBoost completed. Best params: max_depth =", xgb_model$bestTune$max_depth,
    ", eta =", xgb_model$bestTune$eta, "\n")

svm_grid <- expand.grid(C = c(0.1, 1, 10, 100), sigma = c(0.01, 0.05, 0.1))
svm_model <- train(outcome ~ ., data = train_data_caret, method = "svmRadial",
                   tuneGrid = svm_grid, trControl = ctrl, metric = "ROC")
cat("SVM completed. Best C =", svm_model$bestTune$C, "\n")

nnet_grid <- expand.grid(size = c(3, 5, 10), decay = c(0.001, 0.01, 0.1))
nnet_model <- train(outcome ~ ., data = train_data_caret, method = "nnet",
                    tuneGrid = nnet_grid, trControl = ctrl, metric = "ROC", trace = FALSE, maxit = 200)
cat("Neural network completed.\n")

if ("lightgbm" %in% rownames(installed.packages())) {
  lgb_grid <- expand.grid(
    num_leaves = c(15, 31, 63),
    learning_rate = c(0.01, 0.05, 0.1),
    nrounds = 100,
    min_data_in_leaf = 5,
    feature_fraction = 0.8,
    bagging_fraction = 0.8,
    bagging_freq = 5,
    lambda_l1 = 0,
    lambda_l2 = 0
  )
  lgb_model <- train(outcome ~ ., data = train_data_caret, method = "LGBM",
                     tuneGrid = lgb_grid, trControl = ctrl, metric = "ROC", verbose = -1)
  cat("LightGBM completed.\n")
} else {
  lgb_model <- NULL
}

# =================================================================================================
# SECTION 6: Ensemble Methods (Stacking and Voting)
# =================================================================================================

if (require("caretEnsemble", quietly = TRUE)) {
  model_list <- caretList(
    outcome ~ ., data = train_data_caret,
    trControl = ctrl,
    methodList = c("glm", "rf", "xgbTree", "svmRadial"),
    tuneList = list(
      glm = caretModelSpec(method = "glm"),
      rf = caretModelSpec(method = "rf", tuneGrid = rf_grid),
      xgbTree = caretModelSpec(method = "xgbTree", tuneGrid = xgb_grid),
      svmRadial = caretModelSpec(method = "svmRadial", tuneGrid = svm_grid)
    )
  )
  stack_model <- caretStack(model_list, method = "glm", metric = "ROC", trControl = ctrl)
  cat("Stacking model created.\n")
} else {
  stack_model <- NULL
}

predict_probs <- function(model, newdata, model_type) {
  if (model_type %in% c("glm", "rf", "xgbTree", "svmRadial", "nnet", "LGBM")) {
    pred <- predict(model, newdata = newdata, type = "prob")[, "Yes"]
  } else {
    pred <- rep(0.5, nrow(newdata))
  }
  return(pred)
}

val_data_caret <- X_val
colnames(val_data_caret) <- make.names(colnames(val_data_caret))
val_data_caret <- val_data_caret[, colnames(train_data_caret)[-1], drop = FALSE]

probs <- data.frame(
  lr = predict_probs(lr_model, val_data_caret, "glm"),
  rf = predict_probs(rf_model, val_data_caret, "rf"),
  xgb = predict_probs(xgb_model, val_data_caret, "xgbTree"),
  svm = predict_probs(svm_model, val_data_caret, "svmRadial"),
  nnet = predict_probs(nnet_model, val_data_caret, "nnet")
)
if (!is.null(lgb_model)) {
  probs$lgb <- predict_probs(lgb_model, val_data_caret, "LGBM")
}
avg_probs <- rowMeans(probs)
vote_ensemble <- avg_probs
roc_vote <- roc(y_val, vote_ensemble)
auc_vote <- auc(roc_vote)
cat("Voting ensemble AUC on validation set:", round(auc_vote, 3), "\n")

# =================================================================================================
# SECTION 7: Model Evaluation on Test Set
# =================================================================================================

compute_metrics <- function(actual, predicted_prob, threshold = 0.5) {
  predicted_class <- ifelse(predicted_prob >= threshold, 1, 0)
  cm <- confusionMatrix(as.factor(predicted_class), as.factor(actual), positive = "1")
  auc_val <- roc(actual, predicted_prob, quiet = TRUE)$auc
  brier <- mean((predicted_prob - actual)^2)
  logloss <- -mean(actual * log(predicted_prob + 1e-15) + (1-actual) * log(1-predicted_prob + 1e-15))
  return(list(AUC = auc_val, Accuracy = cm$overall["Accuracy"],
              Sensitivity = cm$byClass["Sensitivity"], Specificity = cm$byClass["Specificity"],
              PPV = cm$byClass["Pos Pred Value"], NPV = cm$byClass["Neg Pred Value"],
              Brier = brier, LogLoss = logloss))
}

test_data_caret <- X_test
colnames(test_data_caret) <- make.names(colnames(test_data_caret))
test_data_caret <- test_data_caret[, colnames(train_data_caret)[-1], drop = FALSE]

test_probs <- data.frame(
  lr = predict(lr_model, newdata = test_data_caret, type = "prob")[, "Yes"],
  rf = predict(rf_model, newdata = test_data_caret, type = "prob")[, "Yes"],
  xgb = predict(xgb_model, newdata = test_data_caret, type = "prob")[, "Yes"],
  svm = predict(svm_model, newdata = test_data_caret, type = "prob")[, "Yes"],
  nnet = predict(nnet_model, newdata = test_data_caret, type = "prob")[, "Yes"]
)
if (!is.null(lgb_model)) {
  test_probs$lgb <- predict(lgb_model, newdata = test_data_caret, type = "prob")[, "Yes"]
}
test_probs$vote <- rowMeans(test_probs)

models_names <- colnames(test_probs)
metrics_list <- list()
for (mod in models_names) {
  metrics_list[[mod]] <- compute_metrics(y_test, test_probs[[mod]])
}

metrics_table <- do.call(rbind, lapply(names(metrics_list), function(m) {
  data.frame(Model = m, AUC = metrics_list[[m]]$AUC,
             Accuracy = metrics_list[[m]]$Accuracy,
             Sensitivity = metrics_list[[m]]$Sensitivity,
             Specificity = metrics_list[[m]]$Specificity,
             PPV = metrics_list[[m]]$PPV,
             NPV = metrics_list[[m]]$NPV,
             Brier = metrics_list[[m]]$Brier,
             LogLoss = metrics_list[[m]]$LogLoss)
}))
write.csv(metrics_table, file.path(output_dir, "tables", "model_performance.csv"), row.names = FALSE)

roc_curves <- lapply(models_names, function(m) {
  roc(y_test, test_probs[[m]])
})
names(roc_curves) <- models_names

roc_df <- data.frame()
for (m in models_names) {
  roc_obj <- roc_curves[[m]]
  df_temp <- data.frame(fpr = 1 - roc_obj$specificities, tpr = roc_obj$sensitivities, model = m)
  roc_df <- rbind(roc_df, df_temp)
}
p_roc_all <- ggplot(roc_df, aes(x = fpr, y = tpr, color = model)) +
  geom_line(size = 1.1) +
  geom_abline(linetype = "dashed", alpha = 0.5) +
  scale_color_brewer(palette = "Set1") +
  coord_equal() +
  labs(x = "1 - Specificity", y = "Sensitivity", title = "ROC Curves on Test Set") +
  theme(legend.position = "bottom")
ggsave(file.path(output_dir, "figures", "roc_curves_test.pdf"), p_roc_all, width = 8, height = 6, device = cairo_pdf)

pred_bins <- cut(test_probs$xgb, breaks = seq(0, 1, length.out = 11), include.lowest = TRUE)
calib_df <- aggregate(y_test ~ pred_bins, FUN = mean)
calib_df$pred_mid <- seq(0.05, 0.95, length.out = nrow(calib_df))
p_cal <- ggplot(calib_df, aes(x = pred_mid, y = y_test)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  geom_point(size = 2, color = "#D55E00") +
  geom_line(color = "#0072B2", size = 1) +
  labs(x = "Predicted Probability", y = "Observed Probability", title = "XGBoost Calibration Curve") +
  coord_equal(xlim = c(0,1), ylim = c(0,1)) +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "calibration_curve.pdf"), p_cal, width = 5, height = 5, device = cairo_pdf)

thresholds <- seq(0.01, 0.5, by = 0.01)
net_benefit <- sapply(thresholds, function(th) {
  tp <- sum(test_probs$xgb >= th & y_test == 1)
  fp <- sum(test_probs$xgb >= th & y_test == 0)
  n <- length(y_test)
  (tp/n) - (th/(1-th))*(fp/n)
})
nb_all <- sapply(thresholds, function(th) {
  prev <- mean(y_test)
  prev - (th/(1-th))*1
})
nb_none <- rep(0, length(thresholds))

dca_df <- data.frame(
  threshold = rep(thresholds, 3),
  net_benefit = c(net_benefit, nb_all, nb_none),
  strategy = rep(c("XGBoost", "Treat All", "Treat None"), each = length(thresholds))
)
p_dca <- ggplot(dca_df, aes(x = threshold, y = net_benefit, color = strategy)) +
  geom_line(size = 1.2) +
  scale_color_manual(values = c("XGBoost" = "#2E86AB", "Treat All" = "#A23B72", "Treat None" = "gray50")) +
  labs(x = "Threshold Probability", y = "Net Benefit", title = "Decision Curve Analysis") +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "decision_curve.pdf"), p_dca, width = 6, height = 5, device = cairo_pdf)

# =================================================================================================
# SECTION 8: Interpretability (SHAP, LIME, PDP)
# =================================================================================================

if (require("shapviz", quietly = TRUE)) {
  x_train_matrix <- as.matrix(X_train_final)
  colnames(x_train_matrix) <- make.names(colnames(x_train_matrix))
  x_test_matrix <- as.matrix(X_test)
  colnames(x_test_matrix) <- make.names(colnames(x_test_matrix))
  xgb_raw <- xgb_model$finalModel
  shp <- shapviz(xgb_raw, X_pred = x_test_matrix, X_train = x_train_matrix)
  
  pdf(file.path(output_dir, "figures", "shap_summary_bar.pdf"), width = 8, height = 6)
  sv_importance(shp, kind = "bar") + ggtitle("Global SHAP Feature Importance")
  dev.off()
  
  pdf(file.path(output_dir, "figures", "shap_beeswarm.pdf"), width = 8, height = 6)
  sv_importance(shp, kind = "beeswarm") + ggtitle("SHAP Beeswarm Plot")
  dev.off()
  
  top_features <- names(sort(colMeans(abs(shp$S)), decreasing = TRUE))[1:3]
  for (feat in top_features) {
    p_dep <- sv_dependence(shp, v = feat) + ggtitle(paste("SHAP Dependence:", feat))
    ggsave(file.path(output_dir, "figures", paste0("shap_dependence_", feat, ".pdf")), p_dep, width = 6, height = 5, device = cairo_pdf)
  }
} else {
  cat("shapviz not available. Skipping SHAP analysis.\n")
}

if (require("lime", quietly = TRUE)) {
  explainer <- lime(as.data.frame(X_train_final), model = xgb_model$finalModel, 
                    bin_continuous = TRUE, n_bins = 5)
  test_sample <- as.data.frame(X_test[1:5, ])
  explanation <- lime::explain(test_sample, explainer, n_features = 5, n_permutations = 500)
  write.csv(explanation, file.path(output_dir, "tables", "lime_explanations.csv"), row.names = FALSE)
  p_lime <- plot_features(explanation, ncol = 1) + ggtitle("LIME Explanation for Test Instance 1")
  ggsave(file.path(output_dir, "figures", "lime_example.pdf"), p_lime, width = 8, height = 6, device = cairo_pdf)
}

if (require("pdp", quietly = TRUE)) {
  for (feat in top_features[1]) {
    pd <- partial(xgb_model$finalModel, pred.var = feat, train = as.data.frame(X_train_final), type = "classification")
    p_pdp <- autoplot(pd, smooth = TRUE) + ggtitle(paste("Partial Dependence Plot:", feat))
    ggsave(file.path(output_dir, "figures", paste0("pdp_", feat, ".pdf")), p_pdp, width = 6, height = 5, device = cairo_pdf)
  }
}

# =================================================================================================
# SECTION 9: Unsupervised Learning (PCA and Clustering)
# =================================================================================================

pca_result <- prcomp(X_encoded, scale. = TRUE, center = TRUE)
summary_pca <- summary(pca_result)
var_exp <- summary_pca$importance[2, ]
pca_df <- data.frame(PC = 1:length(var_exp), Variance = var_exp)
p_pca <- ggplot(pca_df[1:20, ], aes(x = PC, y = Variance)) +
  geom_bar(stat = "identity", fill = "#2E86AB") +
  labs(x = "Principal Component", y = "Proportion of Variance Explained", title = "Scree Plot") +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "pca_scree.pdf"), p_pca, width = 6, height = 5, device = cairo_pdf)

pca_scores <- as.data.frame(pca_result$x[, 1:2])
pca_scores$outcome <- factor(y, levels = c(0,1), labels = c("No Hypotension", "Hypotension"))
p_pca_scatter <- ggplot(pca_scores, aes(x = PC1, y = PC2, color = outcome)) +
  geom_point(alpha = 0.5) +
  scale_color_manual(values = c("#2E86AB", "#A23B72")) +
  labs(title = "PCA Projection") +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "pca_scatter.pdf"), p_pca_scatter, width = 6, height = 5, device = cairo_pdf)

set.seed(123)
kmax <- 10
wss <- sapply(1:kmax, function(k) {
  kmeans(pca_scores[, 1:5], centers = k, nstart = 25)$tot.withinss
})
p_elbow <- ggplot(data.frame(k = 1:kmax, wss = wss), aes(x = k, y = wss)) +
  geom_line() + geom_point() +
  labs(x = "Number of clusters", y = "Within-cluster sum of squares", title = "Elbow Method") +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "kmeans_elbow.pdf"), p_elbow, width = 6, height = 5, device = cairo_pdf)

kmeans_fit <- kmeans(pca_scores[, 1:5], centers = 3, nstart = 25)
pca_scores$cluster <- factor(kmeans_fit$cluster)
p_cluster <- ggplot(pca_scores, aes(x = PC1, y = PC2, color = cluster)) +
  geom_point(alpha = 0.5) +
  scale_color_brewer(palette = "Set2") +
  labs(title = "K-means Clustering (k=3)") +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "kmeans_clusters.pdf"), p_cluster, width = 6, height = 5, device = cairo_pdf)

# =================================================================================================
# SECTION 10: Simulated Attention Heatmaps (illustrative)
# =================================================================================================
time <- seq(-10, 0, length.out = 20)
attn_cv <- dnorm(time, mean = -4, sd = 2)
attn_pharma <- dnorm(time, mean = -1.5, sd = 1)
attn_resp <- runif(length(time), 0.05, 0.12)
attn_df <- data.frame(time = rep(time, 3),
                      modality = rep(c("Cardiovascular", "Pharmacological", "Respiratory"), each = length(time)),
                      weight = c(attn_cv, attn_pharma, attn_resp))
p_attn <- ggplot(attn_df, aes(x = time, y = modality, fill = weight)) +
  geom_tile() +
  scale_fill_viridis_c(option = "plasma") +
  labs(x = "Time before event (min)", y = "", title = "Simulated Attention Weights") +
  theme_minimal() +
  theme(panel.grid = element_blank())
ggsave(file.path(output_dir, "figures", "attention_heatmap.pdf"), p_attn, width = 6, height = 4, device = cairo_pdf)

# =================================================================================================
# SECTION 11: User Evaluation Plots (if data available)
# =================================================================================================
user_file <- "user_evaluation.csv"
if (file.exists(user_file)) {
  user_df <- read.csv(user_file)
  if (all(c("dimension", "score") %in% colnames(user_df))) {
    user_summary <- user_df %>% group_by(dimension) %>%
      summarise(mean_score = mean(score, na.rm = TRUE), sd_score = sd(score, na.rm = TRUE))
    p_user <- ggplot(user_summary, aes(x = reorder(dimension, mean_score), y = mean_score)) +
      geom_bar(stat = "identity", fill = "#2E86AB") +
      geom_errorbar(aes(ymin = mean_score - sd_score, ymax = mean_score + sd_score), width = 0.2) +
      coord_flip() +
      labs(x = "", y = "Mean Score (0-5)", title = "User Satisfaction") +
      theme_minimal()
    ggsave(file.path(output_dir, "figures", "user_satisfaction.pdf"), p_user, width = 6, height = 5, device = cairo_pdf)
  }
} else {
  cat("No user evaluation file found.\n")
}

# =================================================================================================
# SECTION 12: System Performance Plots (templates)
# =================================================================================================
perf_data <- data.frame(
  module = c("Data acquisition", "Stream processing", "Feature extraction",
             "Model inference", "Alert generation", "Front-end rendering"),
  response_time_ms = c(45, 22, 38, 52, 28, 200),
  throughput_rps = c(18200, 15234, 12500, 8200, 6500, NA)
)
p_rt <- ggplot(perf_data, aes(x = reorder(module, response_time_ms), y = response_time_ms)) +
  geom_bar(stat = "identity", fill = "#6baed6") +
  coord_flip() +
  labs(x = "", y = "Response time (ms)", title = "System Module Response Times") +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "system_response_time.pdf"), p_rt, width = 7, height = 5, device = cairo_pdf)

perf_throughput <- perf_data[!is.na(perf_data$throughput_rps), ]
p_tp <- ggplot(perf_throughput, aes(x = reorder(module, throughput_rps), y = throughput_rps)) +
  geom_bar(stat = "identity", fill = "#fd8d3c") +
  geom_text(aes(label = scales::comma(throughput_rps)), hjust = -0.2) +
  coord_flip() +
  scale_y_continuous(labels = scales::comma) +
  labs(x = "", y = "Throughput (requests/s)", title = "System Module Throughput") +
  theme_minimal()
ggsave(file.path(output_dir, "figures", "system_throughput.pdf"), p_tp, width = 7, height = 5, device = cairo_pdf)

# =================================================================================================
# SECTION 13: Automated Report Generation (HTML)
# =================================================================================================
sink(file.path(output_dir, "reports", "analysis_summary.txt"))
cat("============================================================\n")
cat("FINAL ANALYSIS SUMMARY\n")
cat("============================================================\n\n")
cat("Data shape:", nrow(original_data), "x", ncol(original_data), "\n")
cat("Number of positive events:", sum(y), "\n")
cat("Proportion positive:", mean(y), "\n\n")
cat("Best performing model (by AUC):", metrics_table$Model[which.max(metrics_table$AUC)], "\n")
cat("Best AUC:", max(metrics_table$AUC), "\n")
cat("Best Accuracy:", max(metrics_table$Accuracy), "\n\n")
cat("All results saved in 'output/' directory.\n")
sink()

cat("\n============================================================\n")
cat("Pipeline execution completed successfully.\n")
cat("All outputs are located in the 'output' folder.\n")
cat("============================================================\n")

# End of script