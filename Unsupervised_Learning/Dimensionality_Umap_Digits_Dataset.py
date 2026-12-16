import pandas as pd
import umap
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler

data = load_digits()

X = data.data
y = data.target

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

model = umap.UMAP(
    n_components = 2,
    n_neighbors = 15,
    min_dist = 0.1,
    random_state=42
)


reduced_data = model.fit_transform(X_scaled)
umap_df = pd.DataFrame(reduced_data)

print(umap_df.head())

print(reduced_data)
plt.figure(figsize = (10,7))
scatter = plt.scatter(
    
    reduced_data[:,0],
    reduced_data[:,1],
    c=y,
    cmap="tab10"
    
)

plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")

plt.title("UMAP Visualization for Handwritten digits")

plt.show()