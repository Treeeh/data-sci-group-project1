---
title: "Heart Disease Prediction Using Decision Trees"
subtitle: "STAT 1100 - Group 4"
date: "2026-11-30"
output:
  pdf_document: default
  word_document: default
Name_Student_ID_GitHub_username:
- "Aryaii, Parmis - 100446043 - porcelinedecay"
- "Francis, Alexsa - 100461357 - Treeeh"
- "Kijima, Kaera - 100435432 - Kaera Kijima"
- "Milenkovic, Stefana - 100462940 - 8bjh"
githup_repo: "https://github.com/Treeeh/data-sci-group-project1.git"
---



# Part 1: Data Cleaning and Summary

## Data Preparation

The original heart disease dataset contained 1,025 observations and 14 variables. Before conducting the analysis, the dataset was examined for duplicate observations and missing values to ensure that the data used for model development were appropriate.


``` r
heart_original <- read.csv("data/heart_original.csv")

original_rows <- nrow(heart_original)

heart_data <- unique(heart_original)

cleaned_rows <- nrow(heart_data)

duplicates_removed <- original_rows - cleaned_rows

print(original_rows)
```

```
## [1] 1025
```

``` r
print(cleaned_rows)
```

```
## [1] 302
```

``` r
print(duplicates_removed)
```

```
## [1] 723
```

A total of 723 duplicate observations were removed, resulting in a cleaned dataset containing 302 unique observations and 14 variables. Removing duplicate observations before partitioning the dataset reduces the risk of identical observations appearing in both the training and testing datasets.

## Conversion of the Response Variable

The response variable, target, was converted from a numerical variable into a categorical factor. A value of 0 represents the absence of heart disease, while a value of 1 represents the presence of heart disease.


``` r
heart_data$target <- factor(
  heart_data$target,
  levels = c(0, 1),
  labels = c("No_Disease", "Disease")
)
```

This conversion allows the response variable to be treated as a categorical outcome for classification using decision trees.

## Missing Values


``` r
sum(is.na(heart_data))
```

```
## [1] 0
```

There were no missing values detected in the cleaned dataset. Therefore, no additional observations needed to be removed due to missing values.

## Class Distribution


``` r
table(heart_data$target)
```

```
## 
## No_Disease    Disease 
##        138        164
```

``` r
round(prop.table(table(heart_data$target)) * 100, 2)
```

```
## 
## No_Disease    Disease 
##       45.7       54.3
```

The cleaned dataset contained 138 observations without heart disease (45.70%) and 164 observations with heart disease (54.30%). Although the disease category contained slightly more observations, the two classes were relatively balanced.

| Heart Disease Status | Frequency | Percentage |
|:---------------------|----------:|-----------:|
| No Disease           | 138       | 45.70%     |
| Disease              | 164       | 54.30%     |
| Total                | 302       | 100.00%    |

# Part 2: Stratified Data Splitting

## Training and Testing Datasets

The cleaned dataset was divided into training and testing datasets using an approximately 80/20 stratified split. Stratified sampling was used to maintain similar proportions of the two response categories in both datasets.

The training dataset will be used to develop the classification model, while the testing dataset will be used to evaluate its predictive performance on observations that were not used during model training.


``` r
library(caret)

set.seed(123)

train_index <- createDataPartition(
  heart_data$target,
  p = 0.80,
  list = FALSE
)

train_data <- heart_data[train_index, ]

test_data <- heart_data[-train_index, ]
```

## Dataset Sizes


``` r
nrow(train_data)
```

```
## [1] 243
```

``` r
nrow(test_data)
```

```
## [1] 59
```

``` r
round(nrow(train_data) / nrow(heart_data) * 100, 2)
```

```
## [1] 80.46
```

``` r
round(nrow(test_data) / nrow(heart_data) * 100, 2)
```

```
## [1] 19.54
```

The training dataset contained 243 observations, representing 80.46% of the cleaned dataset. The testing dataset contained 59 observations, representing 19.54% of the cleaned dataset.

| Dataset  | Observations | Percentage |
|:---------|-------------:|-----------:|
| Training | 243          | 80.46%     |
| Testing  | 59           | 19.54%     |
| Total    | 302          | 100.00%    |

## Training Dataset Class Distribution


``` r
table(train_data$target)
```

```
## 
## No_Disease    Disease 
##        111        132
```

``` r
round(prop.table(table(train_data$target)) * 100, 2)
```

```
## 
## No_Disease    Disease 
##      45.68      54.32
```

The training dataset contained 111 observations without heart disease (45.68%) and 132 observations with heart disease (54.32%).

## Testing Dataset Class Distribution


``` r
table(test_data$target)
```

```
## 
## No_Disease    Disease 
##         27         32
```

``` r
round(prop.table(table(test_data$target)) * 100, 2)
```

```
## 
## No_Disease    Disease 
##      45.76      54.24
```

The testing dataset contained 27 observations without heart disease (45.76%) and 32 observations with heart disease (54.24%).

## Comparison of Class Proportions

| Heart Disease Status | Cleaned Data | Training Data | Testing Data |
|:---------------------|-------------:|--------------:|-------------:|
| No Disease           | 45.70%       | 45.68%        | 45.76%       |
| Disease              | 54.30%       | 54.32%        | 54.24%       |

The proportions of observations with and without heart disease remained approximately the same across the cleaned, training, and testing datasets. This demonstrates that the stratified sampling method successfully preserved the class distribution of the cleaned dataset.

# Part 3: 10-Fold Cross-Validation for Hyperparameter Tuning

To select the complexity parameter(cp), 10-fold cross-validation was applied to the training data using the "train()" function from the caret package. The data were randomly split into 10 folds. The model was trained on 9 folds and validated on the remaing fold, and this was repeated until every fold had been used for validation once. 10 different cp values were tested automatically.


``` r
library(rpart)
library(rpart.plot)
library(caret)

train_data<-read.csv("data/train_data.csv")
train_data$target<-factor(train_data$target, levels = c("No_Disease", "Disease"))

set.seed(123)

ctrl<-trainControl(method="cv", number=10)
cv_model<-train(target ~., data=train_data, method="rpart", trControl=ctrl, tuneLength=10)

print(cv_model)
```

```
## CART 
## 
## 243 samples
##  13 predictor
##   2 classes: 'No_Disease', 'Disease' 
## 
## No pre-processing
## Resampling: Cross-Validated (10 fold) 
## Summary of sample sizes: 218, 219, 218, 219, 219, 219, ... 
## Resampling results across tuning parameters:
## 
##   cp          Accuracy   Kappa    
##   0.00000000  0.8068333  0.6090068
##   0.05705706  0.8483333  0.6874870
##   0.11411411  0.7780000  0.5533810
##   0.17117117  0.7780000  0.5533810
##   0.22822823  0.7780000  0.5533810
##   0.28528529  0.7780000  0.5533810
##   0.34234234  0.7780000  0.5533810
##   0.39939940  0.7780000  0.5533810
##   0.45645646  0.7780000  0.5533810
##   0.51351351  0.6541667  0.2772682
## 
## Accuracy was used to select the optimal model using the largest value.
## The final value used for the model was cp = 0.05705706.
```

``` r
cv_model$bestTune
```

```
##           cp
## 2 0.05705706
```


``` r
plot(cv_model$results$cp, cv_model$results$Accuracy, type="b", xlab="cp", ylab="Accuracy(10-fold CV)", main="Accuracy vs. CP")
```

![](Group4_STAT1100_Report_files/figure-latex/cv-plot-1.pdf)<!-- --> 

The validation accuracy peaks at cp=0.057(Accuracy=0.848). A cp of 0, which allowed the tree grow fully, gave a lower accuracy because the tree overfits the training data. Larger cp values gave a lower accuracy because the tree became too simple. Therefore, cp=0.057 is used for the final model.

 # Plot the decision tree
rpart.plot(cv_model$finalModel,
            type=2,
            extra=104,
            fallen.leaves=TRUE,
            main="Decision Tree for Disease Prediction")
            
# Part 4 Final Testing & Performance Evaluation via table()            
library(lattice)
library(rpart)
install.packages("rpart.plot")
library(rpart.plot)

#Make Predictions from test data and use to make confusion matrix table

predictions<-predict(cv_model,newdata = test_data)
confusion_table<-table(Actual=test_data$target,Predicted=predictions)
print(confusion_table)

#Calculates accuracy
correct_counts<-sum(diag(confusion_table))
total_counts<-sum(confusion_table)
test_accuracy<-correct_counts/total_counts
cat("Final Test Accuracy Rate:",round(test_accuracy*100,2),"%\n")
sensitivity<-confusion_table["Disease","Disease"]/sum(confusion_table["Disease",])
specificity<-confusion_table["No_Disease","No_Disease"]/sum(confusion_table["No_Disease",])
cat("Sensitivity:",round(sensitivity*100,2),"%\n")
cat("Specificity:",round(specificity*100,2),"%\n")

