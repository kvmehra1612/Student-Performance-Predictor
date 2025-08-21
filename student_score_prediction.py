# Import required libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Creating sample data of hours studied and scores
data = {
    'Hours': [2.5, 5.1, 3.2, 8.5, 3.5, 1.5, 9.2, 5.5, 8.3, 2.7,
              7.7, 5.9, 4.5, 3.3, 1.1, 8.9, 2.5, 1.9, 6.1, 7.4],
    'Scores': [21, 47, 27, 75, 30, 20, 88, 60, 81, 25,
               85, 62, 41, 42, 17, 95, 30, 24, 67, 69]
}
df = pd.DataFrame(data)

# Plotting histogram of study hours
plt.hist(df['Hours'], bins=8, edgecolor='black')
plt.title('Study Hours Distribution')
plt.xlabel('Hours')
plt.ylabel('Count')
plt.savefig('hours_distribution.png')
plt.show()

# Checking correlation between columns using heatmap
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.show()

# Splitting data into inputs (X) and output (y)
X = df[['Hours']]
y = df['Scores']

# Splitting into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Making and training the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predicting scores for test data
y_pred = model.predict(X_test)

# Plotting actual data and regression line
sns.scatterplot(x='Hours', y='Scores', data=df)
plt.plot(df['Hours'], model.predict(X), color='red')  # regression line
plt.title('Regression Line - Study vs Score')
plt.xlabel('Hours')
plt.ylabel('Scores')
plt.savefig('regression_line.png')
plt.show()

# Checking model accuracy using MAE
mae = mean_absolute_error(y_test, y_pred)
print('Mean Absolute Error:', mae)

# --- NEW SECTION: Bar graph of 8 predicted values ---

# New input hours to test
new_hours = [[1], [2], [3], [4], [5], [6], [7], [8]]
new_preds = model.predict(new_hours)

# Plotting the bar graph
plt.figure(figsize=(6, 4))
plt.bar([str(h[0]) for h in new_hours], new_preds, color='orange')
plt.title("Predicted Scores for 8 Students")
plt.xlabel("Hours Studied")
plt.ylabel("Predicted Exam Score")
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('predicted_scores_8_students.png')
plt.show()
