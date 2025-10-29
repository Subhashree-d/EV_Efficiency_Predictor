import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# --- Load Dataset ---
file_path = "Electric_Vehicle_Population_Size_History_By_County_.csv"
df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# --- Clean Numeric Columns ---
numeric_cols = [
    'Battery Electric Vehicles (BEVs)',
    'Plug-In Hybrid Electric Vehicles (PHEVs)',
    'Electric Vehicle (EV) Total',
    'Non-Electric Vehicle Total',
    'Total Vehicles',
    'Percent Electric Vehicles'
]

# Remove commas and convert to float
for col in numeric_cols:
    df[col] = df[col].astype(str).str.replace(',', '').astype(float)

# --- Define Features and Target ---
features = ['Battery Electric Vehicles (BEVs)', 'Plug-In Hybrid Electric Vehicles (PHEVs)', 'Total Vehicles']
target = 'Percent Electric Vehicles'

# Drop missing values
df = df.dropna(subset=features + [target])

X = df[features]
y = df[target]

# --- Split Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Scale Features ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Train Models ---
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1)
}

results = {}

# --- Evaluate Models ---
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results[name] = {"MSE": mse, "R2": r2, "Predictions": y_pred}

    print(f"\n{name}")
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")

print("\n✅ Model training and evaluation complete!")

# --- Visualization 1: Actual vs Predicted ---
plt.figure(figsize=(10, 6))
for name, result in results.items():
    plt.scatter(y_test, result["Predictions"], label=name, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label="Perfect Prediction Line")
plt.xlabel("Actual % Electric Vehicles")
plt.ylabel("Predicted % Electric Vehicles")
plt.title("Actual vs Predicted Values (EV Efficiency Models)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- Visualization 2: R² Comparison Bar Chart ---
plt.figure(figsize=(8, 5))
r2_scores = [results[m]["R2"] for m in results]
plt.bar(results.keys(), r2_scores, color=['steelblue', 'orange', 'green'])
plt.ylabel("R² Score")
plt.title("Model Performance Comparison")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()
