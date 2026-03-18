## Underwriting Report for Risk Committee

### 1. Executive Summary
The current portfolio comprises 50 merchants, predominantly in the low-risk category, with only two classified as high-risk. The total monthly transaction volume is $4,382,000 with an overall dispute rate of 0.0008. While our risk model is conservative, with an expected loss rate of 0.0031 compared to an assumed rate of 0.05, operational focus should shift towards the few high-risk merchants to mitigate potential losses.

### 2. Portfolio Overview
- Total Merchants: 50
- Geographical Reach: 23 countries
- Total Monthly Volume: $4,382,000
  - Low Risk Volume: $4,248,000
  - High Risk Volume: $134,000
- Expected Monthly Loss: $13,525.56
- Overall Dispute Rate: 0.0008

### 3. Risk Model Findings
- Models Utilized: Logistic Regression (primary), Decision Tree (secondary)
- Model AUC: 0.571 indicating moderate predictive performance
- Risk Distribution: 48 low, 2 high, 0 medium
- Key Risk Drivers: Significant factors include API risk flag, region, and average ticket size
- Dispute Rates: Low risk band at 0.000683, High risk band at 0.00244

### 4. Red Flags & Watch List
Merchants in high-risk category requiring immediate attention:
- **MedSpa Wellness Co (M002)**, USA: Monthly volume of $89,000, dispute rate of 0.0024
- **LaseyAway Beauty (M005)**, USA: Monthly volume of $45,000, dispute rate of 0.0025

Although not high risk, the predicted risk probability for **Margaritaville Ventures (M007)**, requires monitoring due to significant monthly volume ($156,000) and a risk probability of 0.27.

### 5. Recommendations
- **Close Monitoring**: Regularly review and dynamically adjust risk assessments for MedSpa Wellness Co and LaseyAway Beauty.
- **Engagement Strategy**: Initiate direct engagements with high-risk merchants to discuss risk mitigation strategies and compliance.
- **Model Enhancement**: Improve model precision, focusing on augmenting the risk prediction capabilities, as currently demonstrated by a modest AUC score.
- **Risk Pricing**: Ensure that high-risk merchants have pricing reflecting their risk level to mitigate potential losses.

### 6. Appendix
- **Assumptions**: Assumed loss rate is 0.05, while expected is considerably lower at 0.0031.
- **Limitations**: Model AUC at 0.571 indicates room for enhancement in predictive power. Low merchant count in medium and high-risk bands limits data granularity.

The emphasis should remain on proactively addressing the highlighted risks while considering these recommendations to bolster portfolio health and maintain business resilience.