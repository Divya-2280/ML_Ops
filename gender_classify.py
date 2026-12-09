import mlflow
mlflow.set_experiment("Gender_Clothing_Classification")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

df_all = pd.read_csv("data/retail_sales.csv")
df = df_all[df_all['Product Category'] == 'Clothing']
print("Clothing rows:", len(df))

le = LabelEncoder()
df['Gender_encoded'] = le.fit_transform(df['Gender'])
print("Classes:", le.classes_)

X = df[['Age', 'Quantity', 'Price per Unit', 'Total Amount']]
y = df['Gender_encoded']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(classification_report(y_test, y_pred))
# MLflow lo save cheyadam
with mlflow.start_run():
    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("category", "Clothing")
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    print("Logged to MLflow!")
# Friend laaga - Sales by Gender and Category
sales = df_all.groupby(['Product Category', 'Gender'])['Total Amount'].sum().unstack()
print(sales)

ax = sales.plot(kind='bar', figsize=(8, 5), color=['#C2185B', '#0D4F4A'])
ax.set_xlabel("Product Category")
ax.set_ylabel("Total Sales ($)")
ax.set_title("Sales by Gender and Category")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title="Gender")

# Prathi bar paina $ amount rayadaniki
for container in ax.containers:
    ax.bar_label(container, fmt='$%d', padding=3)

plt.tight_layout()
plt.savefig("gender_distribution.png")
print("Bar graph saved!")

with mlflow.start_run():
    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("category", "Clothing")
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_artifact("gender_distribution.png")