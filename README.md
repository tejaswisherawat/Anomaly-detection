# Retail Anomaly Detection: A Comparative Multivariate Study

Detecting transaction-level anomalies and systemic temporal shocks in the Sample Superstore dataset using Statistical, Tree-based, Density-based, and Neural-Network methodologies.

## 📌 Project Overview
In retail operations, anomalies can represent anything from basic data-entry errors to massive enterprise purchases, toxic margin losses, or supply chain shocks. This project conducts a rigorous comparative study of multiple anomaly detection algorithms to identify irregular purchasing behaviors in a standard retail dataset. 

Moving beyond basic univariate thresholds, this study evaluates models in a 4-dimensional feature space, compares their decision boundaries, and cross-references transaction-level (micro) outliers with weekly time-series (macro) revenue shocks.

## 📊 Dataset
* **Source:** Sample Superstore Dataset (9,994 retail transaction records).
* **Target Features:** `Sales`, `Quantity`, `Discount`, and `Profit`.
* **Nature:** Highly right-skewed revenue distribution with symmetric, leptokurtic profit distributions (fat tails).

## 🛠️ Tech Stack
* **Language:** Python
* **Data Processing:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (PCA, StandardScaler, MinMaxScaler, Jaccard Score)
* **Anomaly Detection (PyOD):** * Cluster-based Local Outlier Factor (`CBLOF`)
  * Isolation Forest (`IForest`)
  * Auto-Encoders (`AutoEncoder`)
* **Visualization:** `matplotlib`, `seaborn`

## 🔬 Methodology & Phases

### 1. Exploratory Data Analysis (EDA) & Baseline
Established the dataset schema, cleaned categorical noise, and analyzed the central tendencies and correlations. Discovered that the majority of transactions are tightly clustered around low-value, low-profit margins, setting the stage for outlier detection.

### 2. Univariate Anomaly Detection
Deployed the **3-Sigma Rule** and **Isolation Forest** on individual features. 
* **Sales:** Caught massive enterprise technology purchases (e.g., $22k Cisco Systems).
* **Profit:** Caught highly discounted items causing toxic losses (e.g., -$6.6k on 3D Printers).

### 3. Multivariate Model Training & Decision Boundaries
Trained CBLOF, Isolation Forest, and Auto-Encoders on a scaled 4D feature space (`Sales`, `Quantity`, `Discount`, `Profit`). Generated 2D contour maps to visualize how different algorithms define "normal":
* **Isolation Forest:** Creates rigid, axis-aligned splits to isolate global outliers.
* **CBLOF:** Creates density bubbles to flag locally isolated transactions.
* **Auto-Encoder:** Learns a continuous reconstruction band to flag non-linear deviations.

### 4. Dimensionality Reduction & Time-Series Cross-Validation
* **PCA Projections:** Projected the 4D predictions into a 2D PCA space to visually validate algorithmic consensus.
* **Jaccard Similarity:** Computed intersection-over-union scores, revealing that Isolation Forest and Auto-Encoders share high agreement (~0.69) on global outliers, while CBLOF identifies unique local anomalies (~0.11).
* **Time-Series Analysis:** Aggregated data into a weekly timeline with a 12-week rolling average to detect macro-revenue shocks. Cross-referenced these shocks with micro-predictions to prove that systemic spikes were driven by individual enterprise transactions, not organic volume surges.

## 💡 Key Business Insights
1. **The "Micro" Drives the "Macro":** Weekly revenue shocks (like end-of-Q1 budget burns or Fall restocking) are not driven by increased foot traffic. They are entirely dictated by 1-2 massive enterprise technology purchases breaking the statistical baseline.
2. **Protecting the Margin:** The most toxic financial losses consistently stem from the combination of high-COGS items (like 3D printers) and autonomous discounting. 
3. **Hybrid Detection is Required:** No single algorithm catches everything. Isolation Forests and Auto-Encoders reliably catch global structural anomalies, but density-based models (CBLOF) are required to catch local, context-specific oddities.

## 👥 Team & Responsibilities

* **Abhishek:** **Data Ingestion & EDA.** Handled initial dataset loading, schema validation, and computed descriptive statistics and feature correlations to establish foundational business logic.
* **Shruti:** **Univariate Detection.** Applied statistical limits (3-sigma) and tree-based models to single features, identifying the primary global outliers driving data skew (enterprise purchases and toxic loss events).
* **Abhinav:** **Multivariate Modeling.** Built and trained the core PyOD detection pipeline (CBLOF, IF, AE). Generated contour visualizations to map out inlier boundaries based on density, separability, and reconstruction error.
* **Tejaswi:** **PCA, Model Consensus & Time-Series.** Executed dimensionality reduction to project 4D anomalies, calculated Jaccard Similarity matrices to quantify model overlap, and developed the weekly rolling-average time-series model to link micro-transaction outliers to macro-level revenue shocks.
