# Mall Customer Segmentation

A clustering project on the Mall Customer dataset, done as part of my ML internship tasks. The goal was to group customers based on their annual income and spending score, comparing different clustering methods to find meaningful customer segments.

Dataset source: [Kaggle - Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

## What This Project Covers

- **Elbow Method** - used to find the optimal number of clusters for K-Means by plotting inertia against different k values
- **K-Means Clustering** - grouped customers into 5 clusters based on income and spending score
- **DBSCAN** - density-based clustering, used to check if there are natural clusters and outliers that K-Means might miss
- **Hierarchical Clustering** - agglomerative clustering with a dendrogram to visualize how clusters merge
- **Silhouette Analysis** - calculated for K-Means, DBSCAN, and Hierarchical clustering to compare how well-separated the clusters are
- **PCA Visualization** - reduced the data to 2 components to visualize the clusters clearly
- **Cluster Profiling** - averaged Age, Income, and Spending Score per cluster to interpret what each segment represents

## Results

K-Means with 5 clusters gave a silhouette score of about 0.55, similar to Hierarchical clustering. The 5 segments identified were:

- Average income, average spending (standard customers)
- High income, high spending (premium customers, most valuable segment)
- Low income, high spending (impulsive spenders)
- High income, low spending (careful spenders, potential upsell target)
- Low income, low spending (budget-conscious customers)

## Project Structure

```
mall-customer-segmentation/
├── app.py                  # clustering script
├── data/
│   └── Mall_Customers.csv
├── plots/
│   ├── elbow_method.png
│   ├── dendrogram.png
│   └── pca_clusters.png
├── requirements.txt
└── README.md
```

## How to Run

1. Clone this repo
2. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
3. Run the script:
   ```
   python app.py
   ```

The clustered dataset is saved as `data/Mall_Customers_clustered.csv`.

## Tools Used

Python, Pandas, Matplotlib, SciPy, Scikit-learn
