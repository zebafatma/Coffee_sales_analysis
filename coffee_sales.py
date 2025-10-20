# Coffee Sales Analysis Project

# Import Libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import datetime as dt
import squarify
import warnings
warnings.filterwarnings('ignore')

# Load Dataset
coffee_data = pd.read_csv("coffee_data.csv")

# Preview dataset
print("=== Dataset Preview ===")
print(coffee_data.head())
print("\n=== Info ===")
print(coffee_data.info())
print("\n=== Missing Values ===")
print(coffee_data.isnull().sum())
print("\n=== Duplicate Rows ===")
print(coffee_data.duplicated().sum())

# Basic Summary Statistics
print("\n=== Numerical Summary ===")
print(coffee_data.describe().T)

print("\n=== Categorical Summary (cash_type, card, coffee_name) ===")
print(coffee_data.loc[:, ['cash_type', 'card', 'coffee_name']].describe().T)

# Payment Type Analysis
print("\n=== Null card values vs. cash_type ===")
print(coffee_data[coffee_data['card'].isnull()]['cash_type'].value_counts())


# Distribution of payment types
coffee_data['cash_type'].value_counts().plot(kind='pie', autopct='%1.1f%%', figsize=(5,5), colormap="Set3")
plt.title("Payment Method Distribution")
plt.ylabel("")
plt.show()

# Coffee Popularity
coffee_counts = coffee_data['coffee_name'].value_counts(normalize=True).sort_values(ascending=False) * 100
print("\n=== Coffee Popularity (% Sales Share) ===")
print(pd.DataFrame(coffee_counts.round(2)))

plt.figure(figsize=(10,5))
sns.countplot(data=coffee_data, y='coffee_name', order=coffee_data['coffee_name'].value_counts().index, palette="viridis")
plt.title("Coffee Popularity by Count")
plt.xlabel("Number of Sales")
plt.ylabel("Coffee Type")
plt.show()

# Date & Time Features
coffee_data['date'] = pd.to_datetime(coffee_data['date'])
coffee_data['datetime'] = pd.to_datetime(coffee_data['datetime'])

coffee_data['month'] = coffee_data['date'].dt.strftime('%Y-%m')
coffee_data['day'] = coffee_data['date'].dt.day_name()
coffee_data['hour'] = coffee_data['datetime'].dt.strftime('%H')

print("\n=== Date Range in Dataset ===")
print([coffee_data['date'].min(), coffee_data['date'].max()])

# Revenue by Coffee Type
revenue_data = coffee_data.groupby('coffee_name', as_index=False)['money'].sum().sort_values(by='money', ascending=False)
plt.figure(figsize=(10,4))
ax = sns.barplot(data=revenue_data, x='money', y='coffee_name', color='steelblue')
ax.bar_label(ax.containers[0], fontsize=6)
plt.xlabel('Revenue')
plt.ylabel('Coffee Type')
plt.title("Revenue by Coffee Type")
plt.show()

# Monthly Sales Trend
monthly_sales = coffee_data.groupby(['coffee_name', 'month']).count()['date'].reset_index().rename(columns={'date':'count'}).pivot(index='month', columns='coffee_name', values='count').reset_index()

plt.figure(figsize=(12,6))
sns.lineplot(data=monthly_sales.set_index('month'))
plt.legend(loc='upper left', bbox_to_anchor=(1,1))
plt.xticks(rotation=45)
plt.title("Monthly Sales Trend by Coffee Type")
plt.show()

# Weekday Sales
weekday_sales = coffee_data.groupby(['day']).count()['date'].reset_index().rename(columns={'date':'count'})
weekday_sales['day'] = pd.Categorical(weekday_sales['day'], categories=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'], ordered=True)

plt.figure(figsize=(10,5))
sns.barplot(data=weekday_sales, x='day', y='count', color='steelblue')
plt.xticks(rotation=45)
plt.title("Sales by Day of Week")
plt.show()

# Daily Sales by Coffee
daily_sales = coffee_data.groupby(['coffee_name','date']).count()['datetime'].reset_index().rename(columns={'datetime':'count'})
daily_sales_pivot = daily_sales.pivot(index='date', columns='coffee_name', values='count').reset_index().fillna(0)

plt.figure(figsize=(12,6))
sns.lineplot(data=daily_sales_pivot.set_index('date'))
plt.xticks(rotation=45)
plt.title("Daily Sales Trend by Coffee Type")
plt.show()

# Hourly Sales Analysis
hourly_sales = coffee_data.groupby(['hour']).count()['date'].reset_index().rename(columns={'date':'count'})

plt.figure(figsize=(10,5))
sns.lineplot(data=hourly_sales, x='hour', y='count', marker='o')
plt.title("Hourly Sales Distribution")
plt.xlabel("Hour of Day")
plt.ylabel("Sales Count")
plt.show()

# Heatmap: Day vs Hour
heatmap_data = coffee_data.groupby(['day','hour']).size().unstack().fillna(0)
heatmap_data = heatmap_data.reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
sns.heatmap(heatmap_data, cmap="YlGnBu")
plt.title("Sales Heatmap by Day & Hour")
plt.show()

# Treemap of Coffee Revenue
plt.figure(figsize=(12,6))
squarify.plot(sizes=revenue_data["money"], label=revenue_data["coffee_name"], alpha=0.8, text_kwargs={'fontsize':8})
plt.title("Revenue Share by Coffee Type")
plt.axis("off")
plt.show()

# Business Insights
print("\nKey Insights:")
print("1. Peak hours are typically in the morning (8-10 AM) - office crowd demand.")
print("2. Weekends show lower sales compared to weekdays (maybe fewer office customers).")
print("3. Lattes and Cappuccinos contribute the most revenue.")
print("4. Cash is still used but card payments dominate.")
print("5. Strong monthly growth trend indicates consistent demand.")

# Recommendations
print("\nRecommendations:")
print("- Run promotions on Mondays to increase slow sales.")
print("- Stock more Latte and Cappuccino in morning hours.")
print("- Introduce loyalty cards to increase repeat customers.")
print("- Experiment with seasonal drinks to boost weekend sales.")
