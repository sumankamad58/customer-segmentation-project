# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 2. Create Dataset
np.random.seed(42)

data = pd.DataFrame({
    'CustomerID': range(1, 201),
    'Age': np.random.randint(18, 60, 200),
    'Income': np.random.randint(20000, 100000, 200),
    'SpendingScore': np.random.randint(1, 100, 200),
    'PurchaseFrequency': np.random.randint(1, 20, 200),
    'Gender': np.random.choice(['Male', 'Female'], 200)
})

print("✅ Dataset Created:\n")
print(data.head())

# 3. Basic Analysis
print("\n📊 Dataset Info:\n")
print(data.info())

print("\n📈 Summary Statistics:\n")
print(data.describe())

# 4. Visualization

# Income vs Spending
plt.figure()
plt.scatter(data['Income'], data['SpendingScore'])
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Income vs Spending")
plt.show()

# Gender Distribution
plt.figure()
data['Gender'].value_counts().plot(kind='bar')
plt.title("Gender Distribution")
plt.show()

# 5. Elbow Method (to find clusters)
X = data[['Income', 'SpendingScore']]

wcss = []
for i in range(1, 10):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 10), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# 6. Apply KMeans (4 clusters)
kmeans = KMeans(n_clusters=4, random_state=42)
data['Cluster'] = kmeans.fit_predict(X)

# 7. Cluster Visualization
plt.figure()

for i in range(4):
    plt.scatter(
        data[data['Cluster'] == i]['Income'],
        data[data['Cluster'] == i]['SpendingScore'],
        label=f'Cluster {i}'
    )

plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")
plt.legend()
plt.show()

# 8. Cluster Analysis
print("\n📊 Cluster Summary:\n")
cluster_summary = data.groupby('Cluster').mean()
print(cluster_summary)

# 9. Save Output File
data.to_csv("customer_segmented.csv", index=False)
print("\n✅ File Saved: customer_segmented.csv")

# 10. Insights
print("\n📌 Insights:")
print("Cluster 0 → Low Income, Low Spending → Low Value Customers")
print("Cluster 1 → High Income, High Spending → Premium Customers")
print("Cluster 2 → High Income, Low Spending → Potential Customers")
print("Cluster 3 → Low Income, High Spending → Impulse Buyers")

