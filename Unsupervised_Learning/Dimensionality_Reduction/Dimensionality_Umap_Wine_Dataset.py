import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import umap

from sklearn.preprocessing import StandardScaler

from sklearn.datasets import load_wine
# UMAP :- Uniform Manifold Approximation and projection
# importing the data and converting the data to dataframe
data = load_wine()

df = pd.DataFrame(
    data.data,
    columns= data.feature_names
)

print(df.head())

print(list(data.target_names))

print(df.shape)
print(df.info())


# visualising the data in 2D/3D :- feature extraction

scaler = StandardScaler() # to scale the similar range

scaled_data = scaler.fit_transform(df)

print(scaled_data)

# Apply Umap

umap_model = umap.UMAP(
    
    n_components=3,
    
    n_neighbors= 15,
    
    min_dist= 0.1,
    
    random_state= 42
)
 
 
reduced_data = umap_model.fit_transform(scaled_data)    
 
umap_df = pd.DataFrame(reduced_data)

print(umap_df.head())

# 2D visulisation of data 

# plt.figure(figsize=(8,6))

# plt.scatter(
#     umap_df[0],
#     umap_df[1],
#     c=data.target,
#     cmap = "viridis",
#     s=40   
# )
# plt.xlabel("UMAP Dimension 1")
# plt.ylabel("UMAP Dimension 2")
# plt.title(" Wine dataset - Umap visualisation")
# plt.colorbar(label="Wine classes")

# plt.show()

# 3D visulisation of data

fig = plt.figure(figsize=(10,7))

ax = fig.add_subplot(111,projection="3d")

scatter = ax.scatter(
    reduced_data[:,0],
    reduced_data[:,1],
    reduced_data[:,2],
    c = data.target,
    cmap = 'viridis',
    s=40 
)

ax.set_xlabel("UMAP Dimention 1")
ax.set_ylabel("UMAP Dimention 2")
ax.set_zlabel("UMAP Dimention 3")
ax.set_title("3D Umap Visualization")
plt.colorbar(scatter, label="Wine Class")
plt.show() 


"""1 Experiments with UMAP
2
3
4 Experiment 1 : Change n_neighbors
5
6 n_neighbors = 5
7 n_neighbors = 50
8
9 Experiment 2 : change min_dist
10 min_dist=0.01
11 min_dist=0.8
12
13 Experiement :Change dimension
14 n_components = 3

84
"""