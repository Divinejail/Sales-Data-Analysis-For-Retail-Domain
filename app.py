import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import streamlit as st

# Title
st.title("Sales Data Analysis for Retail Store")
st.text("This app provides insights into sales data for a retail store, including descriptive statistics, inferential statistics, and visualization.")
# create the dataset
np.random.seed(42)

data = {
    'product_id': range(1, 21),
    'product_name': [f'Product{i}' for i in range(1, 21)],
    'category': np.random.choice(['Electronic', 'Clothing', 'Home', 'Sport'], 20),
    'units_sold': np.random.poisson(lam=20, size=20),
    'sales_date': pd.date_range(start='2023-01-01', periods=20, freq='D')
}

sales_data = pd.DataFrame(data)

# Display the dataset
st.subheader("Sales Data")
st.dataframe(sales_data)

# save CSV
sales_data.to_csv('sales_data.csv', index=False)

# Descriptive statistics
descriptive_stat = sales_data['units_sold'].describe()
st.subheader("Descriptive Statistics for Units Sold")
st.write(descriptive_stat)

mean_sales = sales_data['units_sold'].mean()
median_sales = sales_data['units_sold'].median()
mode_sales = sales_data['units_sold'].mode()[0]
variance_sales = sales_data['units_sold'].var()
std_derivation_sales = sales_data['units_sold'].std()

category_stat = sales_data.groupby('category')['units_sold'].agg(['sum', 'mean', 'std']).reset_index()

st.subheader("Statistical Analysis")
st.write(f"Mean Units sold: {mean_sales}")
st.write(f"Median Units sold: {median_sales}")
st.write(f"Mode Units sold: {mode_sales}")
st.write(f"Variance Units sold: {variance_sales}")
st.write(f"Std Deviation Units sold: {std_derivation_sales}")

st.subheader("Category Statistics")
st.dataframe(category_stat)

# Inferential statistics
confidence_level = 0.95
std_deviation_sales = sales_data['units_sold'].std()
degrees_freedom = len(sales_data['units_sold']) - 1
sample_standard_error = std_deviation_sales / np.sqrt(len(sales_data['units_sold']))
t_score = stats.t.ppf((1 + confidence_level) / 2, degrees_freedom)
margin_of_error = t_score * sample_standard_error
confidence_interval = (mean_sales - margin_of_error, mean_sales + margin_of_error)

st.subheader("Confidence Interval for Mean of Units Sold")
st.write(confidence_interval)

# Hypothesis testing
t_statistic, p_value = stats.ttest_1samp(sales_data['units_sold'], 20)
st.subheader("Hypothesis Testing (t-test)")
st.write(f"T-statistic: {t_statistic}, p-value: {p_value}")

if p_value < 0.05:
    st.write("Reject the null hypothesis: The mean units sold is different from 20.")
else:
    st.write("Fail to reject the null hypothesis: The mean units sold is not different from 20.")

# Visualization
sns.set(style='whitegrid')

# Histogram
fig1, ax1 = plt.subplots(figsize=(10, 6))
sns.histplot(sales_data['units_sold'], bins=10, kde=True, ax=ax1)
ax1.set_title('Distribution of Units Sold')
ax1.set_xlabel('Units Sold')
ax1.set_ylabel('Frequency')
ax1.axvline(mean_sales, color='red', linestyle='--', label='Mean')
ax1.axvline(median_sales, color='orange', linestyle='--', label='Median')
ax1.axvline(mode_sales, color='green', linestyle='--', label='Mode')
ax1.legend()
st.pyplot(fig1)

# Boxplot
fig2, ax2 = plt.subplots(figsize=(10, 6))
sns.boxplot(x=sales_data['category'], y=sales_data['units_sold'], ax=ax2)
ax2.set_title('Box Plot of Units Sold by Category')
ax2.set_xlabel('Category')
ax2.set_ylabel('Units Sold')
st.pyplot(fig2)

# Barplot
fig3, ax3 = plt.subplots(figsize=(10, 6))
sns.barplot(x=sales_data['category'], y=sales_data['units_sold'], ax=ax3)
ax3.set_title('Total Units Sold by Category')
ax3.set_xlabel('Category')
ax3.set_ylabel('Units Sold')
st.pyplot(fig3)
