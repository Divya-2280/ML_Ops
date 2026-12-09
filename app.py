import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Gender Classify - Clothing", page_icon="👗", layout="centered")
st.title("👗 Gender Classification - Clothing")

# --- ML WORKFLOW ---
st.subheader("🔄 ML Workflow")
st.markdown("""
**1. Data Collection:** retail_sales.csv nundi data teesukovadam  
**2. Data Filtering:** Product Category == Clothing mathrame teesukovadam  
**3. Preprocessing:** Gender ni 0/1 ga marchadam (Label Encoding) + Scaling  
**4. Train-Test Split:** 80% Train, 20% Test  
**5. Model Training:** Logistic Regression tho train cheyadam  
**6. Evaluation:** Accuracy, Confusion Matrix tho check cheyadam  
**7. Prediction:** Kottha customer details isthe Gender predict cheyadam
""")

# Model train
df_all = pd.read_csv("data/retail_sales.csv")
df = df_all[df_all['Product Category'] == 'Clothing']

le = LabelEncoder()
df['Gender_encoded'] = le.fit_transform(df['Gender'])
X = df[['Age', 'Quantity', 'Price per Unit', 'Total Amount']]
y = df['Gender_encoded']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
model = LogisticRegression()
model.fit(X_train_s, y_train)
acc = accuracy_score(y_test, model.predict(X_test_s))
st.info(f"✅ Model Accuracy: {acc:.2f} | Clothing Rows: {len(df)}")

# Prediction
st.subheader("📝 Details Enter Chey")
age = st.slider("Age", 18, 70, 30)
qty = st.number_input("Quantity", 1, 5, 1)
price = st.number_input("Price per Unit", 10, 500, 100)
total = st.number_input("Total Amount", 10, 2000, 100)

if st.button("Predict Gender"):
    pred = model.predict(scaler.transform([[age, qty, price, total]]))[0]
    st.success(f"Predicted Gender: {le.inverse_transform([pred])[0]} 🎉")

# Graph - chinna size lo
st.subheader("📊 Sales by Gender and Category")
st.image("gender_distribution.png", width=600)