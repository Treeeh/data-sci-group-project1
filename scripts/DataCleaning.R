# STAT 1100 Group Project
# Data Cleaning and Summary

# Load the required packadges
library(caret)
library(rpart)
library(rpart.plot)

#Import the original heart disease dataset
heart_original <-read.csv("data/heart_original.csv")

# Count the original number of rows
original_rows<-nrow(heart_original)
print(original_rows)

# Remove duplicate rows
heart_data<-unique(heart_original)

# Count the number of rows after cleaning
cleaned_rows<-nrow(heart_data)
print(cleaned_rows)

# Calculate the number of duplicate rows removed
duplicates_removed<-original_rows - cleaned_rows
print(duplicates_removed)

# Convert the target variable into a categorical factor
heart_data$target<-factor(
  heart_data$target,
  levels=c(0, 1),
  labels = c("No_Disease", "Disease")
)

# Display the class breakdown
table(heart_data$target)

# Display the class proportions
prop.table(table(heart_data$target)) * 100

# Check for missing values
sum(is.na(heart_data))

# Export the cleaned dataset
write.csv(heart_data,
          "data/heart_cleaned.csv",
          row.names = FALSE)