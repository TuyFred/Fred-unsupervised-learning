# Verified preliminary results — Question 1

These values were produced by executing the supplied `isoko_customers.csv` through the project notebook.

## Dataset and cleaning
- Original dataset: 305 rows and 10 columns.
- Exact duplicate rows: 5.
- Records after exact duplicate removal: 300.
- Missing values before cleaning: Age 6; MonthlyIncome_RWF 8; Distance_km 5.
- Missing numeric values were median-imputed after duplicate removal.
- No out-of-range values were detected in the checked numeric fields.

## Cluster selection and K-Means
- Tested k = 2 through 8 using inertia and average silhouette score.
- Highest silhouette score: k = 3 (approximately 0.55).
- k = 4 had a similar but slightly lower silhouette score (approximately 0.54); the elbow curve also supports a compact three-group solution.
- Selected k = 3.
- Cluster sizes:
  - Cluster 0: 65 customers (21.67%).
  - Cluster 1: 175 customers (58.33%).
  - Cluster 2: 60 customers (20.00%).

## Initial interpretation of the segments
| Cluster | Evidence from mean profile | Suggested segment name | Possible action |
|---|---|---|---|
| 0 | Mean monthly income about RWF 909,208; mean basket about RWF 52,406; 5.18 visits/month; average age 45.75; mean distance 6.46 km | High-spend, less-frequent shoppers | Offer premium bundles, personalised high-value offers, and convenient click-and-collect/delivery options to address distance. |
| 1 | Mean monthly income about RWF 244,829; mean basket about RWF 11,095; 4.87 visits/month; average age 30.33; MoMo share about 67.69% | Mainstream, price-conscious shoppers | Use affordable bundles, value promotions, and Mobile Money-friendly offers. |
| 2 | 15.77 visits/month; mean basket about RWF 6,177; mean monthly income about RWF 225,675; membership about 51.65 months; MoMo share about 22.75% | Frequent, loyal small-basket shoppers | Use loyalty points, repeat-visit rewards, and add-on offers that encourage a slightly larger basket. |

Names are working interpretations based on averages; validate them against the complete profiles before submitting.

## Hierarchical clustering comparison
- Ward hierarchical clustering with k = 3 was compared against K-Means.
- Adjusted Rand Index: approximately 0.9783, indicating very strong agreement between the two partitions.

## PCA
- PC1 explains approximately 45.60% of variance.
- PC2 explains approximately 42.34%.
- First two components together explain approximately 87.94%.
- Two components are sufficient to retain at least 80% of total variance.
- PC1 has strongest absolute loadings for Age (0.52), Membership_Months (0.51), MoMoPayment_Percent (0.43), and VisitsPerMonth (0.40).
- PC2 has strongest absolute loadings for Distance_km (0.53), AvgBasket_RWF (0.51), MonthlyIncome_RWF (0.49), and VisitsPerMonth (0.35).

Possible component labels, to be justified in the report:
- PC1: Customer age, loyalty and payment/visit behaviour.
- PC2: Spending power, basket value and distance.

## Important limitations
1. The dataset is simulated for training and may not represent actual Isoko Supermarket customers.
2. The dataset does not contain historical promotion-response outcomes. Clustering can identify similar customers but cannot prove which offer will cause a purchase.

The notebook includes the plots, tables, and full reproducible code. These results are not a substitute for the student's own explanation and review of the generated visualisations.
