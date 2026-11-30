# STAT 1100 Group Project
# Part 2: Stratified Data Splitting (80/20 Rule)

# Load the rquired packadge
library(caret)

# Import the cleaned heart disease dataset
heart_data<-read.csv("data/heart_cleaned.csv")

# Convert the target variable into a categorical factor
heart_data$target<-factor(
  heart_data$target,
  levels = c("No_Disease", "Disease")
)

# Set the random seed for reproducibility
set.seed(123)

# Generate stratified training indices
train_index<-createDataPartition(
  heart_data$target,
  p=0.80,
  list = FALSE
)

# Create the training dataset
train_data<-heart_data[train_index, ]

# Create the testing dataset
test_data<-heart_data[-train_index, ]

# Display the number of rows in each dataset
print(nrow(train_data))
print(nrow(test_data))

# Display the percentage of data in each dataset
print(nrow(train_data) / nrow(heart_data) *100)
print(nrow(test_data) / nrow(heart_data) *100)

# Display the training dataset class breakdown
print(table(train_data$target))

# Display the testing dataset class breakdown
print(table(test_data$target))

# Display the training dataset class proportions
print(prop.table(table(train_data$target)) *100)

# Display the testing dataset class proportions
print(prop.table(table(test_data$target)) *100)

# Export the training dataset
write.csv(train_data,
          "data/train_data.csv",
          row.names = FALSE)

# Export the testing dataset
write.csv(test_data,
          "data/test_data.csv",
          row.names = FALSE)
