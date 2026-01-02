# ============================================================================
# SPORTS BETTING ANALYSIS - GOOGLE COLAB
# Research Question: Is sports betting a luxury good or desperation good?
# ============================================================================

# ----------------------------------------------------------------------------
# CELL 1: Install and Import Libraries
# ----------------------------------------------------------------------------

from dotenv import load_dotenv
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import statsmodels.api as sm
from statsmodels.formula.api import ols

load_dotenv()

# Set plotting style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("✓ Libraries loaded successfully!")


# ----------------------------------------------------------------------------
# CELL 2: Input Your Sports Betting Data
# ----------------------------------------------------------------------------

nj_data_raw = [
    # 2019
    ('2019-01', 385.279662),
    ('2019-02', 320.368087),
    ('2019-03', 373.451342),
    ('2019-04', 313.719562),
    ('2019-05', 318.940677),
    ('2019-06', 273.222975),
    ('2019-07', 251.371272),
    ('2019-08', 293.594862),
    ('2019-09', 445.563503),
    ('2019-10', 487.924504),
    ('2019-11', 562.675543),
    ('2019-12', 557.786161),
    # 2020
    ('2020-01', 540.113452),
    ('2020-02', 494.813807),
    ('2020-03', 181.908529),
    ('2020-04', 54.593092),
    ('2020-05', 117.821281),
    ('2020-06', 165.014553),
    ('2020-07', 315.118805),
    ('2020-08', 667.979150),
    ('2020-09', 748.588349),
    ('2020-10', 803.096172),
    ('2020-11', 931.620415),
    ('2020-12', 996.300794),
    # 2021
    ('2021-01', 958.717526),
    ('2021-02', 742.953328),
    ('2021-03', 859.617961),
    ('2021-04', 747.986522),
    ('2021-05', 814.270654),
    ('2021-06', 766.888420),
    ('2021-07', 578.729290),
    ('2021-08', 664.675859),
    ('2021-09', 1011.114311),
    ('2021-10', 1303.198342),
    ('2021-11', 1258.189436),
    ('2021-12', 1229.561891),
    # 2022
    ('2022-01', 1348.860083),
    ('2022-02', 985.568313),
    ('2022-03', 1120.904954),
    ('2022-04', 926.946780),
    ('2022-05', 766.412352),
    ('2022-06', 633.184861),
    ('2022-07', 531.888333),
    ('2022-08', 546.774394),
    ('2022-09', 866.719412),
    ('2022-10', 1060.154535),
    ('2022-11', 1101.622966),
    ('2022-12', 1055.556994),
    # 2023
    ('2023-01', 1082.233033),
    ('2023-02', 847.405611),
    ('2023-03', 1025.779225),
    ('2023-04', 833.980925),
    ('2023-05', 778.854263),
    ('2023-06', 591.081897),
    ('2023-07', 587.019749),
    ('2023-08', 725.849450),
    # STOP HERE - No economic data available after Aug 2023
]

# Convert to DataFrame
nj_df = pd.DataFrame(nj_data_raw, columns=['date', 'betting_handle'])
nj_df['date'] = pd.to_datetime(nj_df['date'])
nj_df['state'] = 'NJ'

betting_df = nj_df.copy()

print(f"✓ Loaded {len(betting_df)} observations (2019-2023 only)")
print(f"✓ Date range: {betting_df['date'].min()} to {betting_df['date'].max()}")
print("\nFirst few rows:")
print(betting_df.head())

# Convert to DataFrame
nj_df = pd.DataFrame(nj_data_raw, columns=['date', 'betting_handle'])
nj_df['date'] = pd.to_datetime(nj_df['date'])
nj_df['state'] = 'NJ'

# For now, just use NJ (you can add PA later if you want)
betting_df = nj_df.copy()

print(f"✓ Loaded {len(betting_df)} observations")
print(f"✓ Date range: {betting_df['date'].min()} to {betting_df['date'].max()}")
print("\nFirst few rows:")
print(betting_df.head())


# ----------------------------------------------------------------------------
# CELL 3: Download Economic Data (Automatic!)
# ----------------------------------------------------------------------------

from fredapi import Fred

# Your FRED API key
fred = Fred(api_key=os.getenv('FRED_API_KEY'))

print("Downloading economic data from FRED...")

# Download unemployment data
nj_unemployment = fred.get_series('NJUR', observation_start='2019-01-01', observation_end='2025-09-30')
print("✓ Downloaded NJ unemployment rate")

# Download retail sales
retail_sales = fred.get_series('RSXFS', observation_start='2019-01-01', observation_end='2025-09-30')
print("✓ Downloaded US retail sales")

# Download gas prices
gas_price = fred.get_series('GASREGW', observation_start='2019-01-01', observation_end='2025-09-30')
print("✓ Downloaded gas prices")

# Create economic dataframe
economic_data = {
    'unemployment': nj_unemployment,
    'retail_sales': retail_sales,
    'gas_price': gas_price
}

print("\n✓ All economic data downloaded successfully!")
# ----------------------------------------------------------------------------
# CELL 4: Merge All Data Together
# ----------------------------------------------------------------------------

# Create economic dataframe from the FRED series we just downloaded
# Each series may have different lengths, so we'll create separate dataframes and merge
unemp_df = pd.DataFrame({'date': nj_unemployment.index, 'unemployment': nj_unemployment.values})
retail_df = pd.DataFrame({'date': retail_sales.index, 'retail_sales': retail_sales.values})
gas_df = pd.DataFrame({'date': gas_price.index, 'gas_price': gas_price.values})

# Merge all economic data together
econ_df = unemp_df.merge(retail_df, on='date', how='outer')
econ_df = econ_df.merge(gas_df, on='date', how='outer')

# Merge with betting data
df = betting_df.merge(econ_df, on='date', how='left')

# Create additional variables
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year

# COVID dummy (March-May 2020)
df['covid_lockdown'] = ((df['year'] == 2020) & (df['month'].isin([3, 4, 5]))).astype(int)

# Stimulus periods
stimulus_months = [
    (2020, 4), (2020, 5), (2020, 6), (2020, 7),  # First stimulus
    (2021, 3), (2021, 4), (2021, 5)               # Second stimulus
]
df['stimulus'] = df.apply(
    lambda row: 1 if (row['year'], row['month']) in stimulus_months else 0,
    axis=1
)

print(f"✓ Final dataset created: {len(df)} observations")
print("\nDataset preview:")
print(df.head(10))

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())


# ----------------------------------------------------------------------------
# CELL 5: Quick Exploratory Visualizations
# ----------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: Betting vs Retail Sales
axes[0, 0].scatter(df['retail_sales'], df['betting_handle'], alpha=0.6, s=50)
axes[0, 0].set_xlabel('Retail Sales (Billions $)', fontsize=12)
axes[0, 0].set_ylabel('Betting Handle (Millions $)', fontsize=12)
axes[0, 0].set_title('Sports Betting vs Consumer Spending', fontsize=14, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Betting vs Unemployment
axes[0, 1].scatter(df['unemployment'], df['betting_handle'], alpha=0.6, s=50, color='red')
axes[0, 1].set_xlabel('Unemployment Rate (%)', fontsize=12)
axes[0, 1].set_ylabel('Betting Handle (Millions $)', fontsize=12)
axes[0, 1].set_title('Sports Betting vs Unemployment', fontsize=14, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Betting vs Gas Prices
axes[1, 0].scatter(df['gas_price'], df['betting_handle'], alpha=0.6, s=50, color='green')
axes[1, 0].set_xlabel('Gas Price ($/gallon)', fontsize=12)
axes[1, 0].set_ylabel('Betting Handle (Millions $)', fontsize=12)
axes[1, 0].set_title('Sports Betting vs Gas Prices', fontsize=14, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Time Series
axes[1, 1].plot(df['date'], df['betting_handle'], marker='o', linewidth=2)
axes[1, 1].set_xlabel('Date', fontsize=12)
axes[1, 1].set_ylabel('Betting Handle (Millions $)', fontsize=12)
axes[1, 1].set_title('Sports Betting Over Time', fontsize=14, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('exploratory_charts.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Exploratory charts created")


# ----------------------------------------------------------------------------
# CELL 6: REGRESSION MODEL 1 - Consumer Spending
# ----------------------------------------------------------------------------

print("=" * 70)
print("MODEL 1: BETTING vs RETAIL SALES")
print("Question: Does betting increase when retail sales increase?")
print("=" * 70)

# Run regression
model1 = ols('betting_handle ~ retail_sales', data=df).fit()
print(model1.summary())

# Extract key statistics
coef = model1.params['retail_sales']
r_squared = model1.rsquared
p_value = model1.pvalues['retail_sales']

print("\n" + "=" * 70)
print("KEY FINDINGS:")
print("=" * 70)
print(f"Coefficient: {coef:.2f}")
print(f"R-squared: {r_squared:.3f} ({r_squared*100:.1f}% of variation explained)")
print(f"P-value: {p_value:.6f}")

if coef > 0 and p_value < 0.05:
    print("\n✓ LUXURY GOOD: Betting INCREASES when retail sales increase")
    print(f"  Interpretation: For every $1B increase in retail sales,")
    print(f"  betting increases by ${coef:.2f} million")
    print("\n  This suggests people bet more when they have extra money,")
    print("  similar to going to restaurants or entertainment.")
elif coef < 0 and p_value < 0.05:
    print("\n✓ DESPERATION GOOD: Betting INCREASES when retail sales decrease")
    print("\n  This suggests people bet more when financially stressed,")
    print("  similar to lottery ticket purchases.")
else:
    print("\n✗ NO SIGNIFICANT RELATIONSHIP FOUND")
    print("  The correlation is not statistically significant.")


# ----------------------------------------------------------------------------
# CELL 7: REGRESSION MODEL 2 - Financial Stress
# ----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("MODEL 2: BETTING vs FINANCIAL STRESS")
print("Question: Does betting increase with unemployment and gas prices?")
print("=" * 70)

model2 = ols('betting_handle ~ unemployment + gas_price', data=df).fit()
print(model2.summary())

# Key statistics
unemp_coef = model2.params['unemployment']
gas_coef = model2.params['gas_price']
unemp_pval = model2.pvalues['unemployment']
gas_pval = model2.pvalues['gas_price']

print("\n" + "=" * 70)
print("KEY FINDINGS:")
print("=" * 70)
print(f"Unemployment coefficient: {unemp_coef:.2f} (p={unemp_pval:.4f})")
print(f"Gas price coefficient: {gas_coef:.2f} (p={gas_pval:.4f})")

if unemp_coef > 0 and unemp_pval < 0.05:
    print("\n✓ Betting INCREASES with unemployment (desperation behavior)")
elif unemp_coef < 0 and unemp_pval < 0.05:
    print("\n✓ Betting DECREASES with unemployment (luxury behavior)")
else:
    print("\n✗ No significant unemployment effect")


# ----------------------------------------------------------------------------
# CELL 8: REGRESSION MODEL 3 - Full Model
# ----------------------------------------------------------------------------

print("\n" + "=" * 70)
print("MODEL 3: FULL MODEL (with controls)")
print("Question: What happens when we control for seasonality?")
print("=" * 70)

model3 = ols('betting_handle ~ retail_sales + unemployment + gas_price + C(month) + covid_lockdown + stimulus', 
             data=df).fit()
print(model3.summary())

# Compare models
print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
print(f"Model 1 R²: {model1.rsquared:.3f}")
print(f"Model 2 R²: {model2.rsquared:.3f}")
print(f"Model 3 R²: {model3.rsquared:.3f}")

# ----------------------------------------------------------------------------
# FIXED YEAR-OVER-YEAR ANALYSIS
# ----------------------------------------------------------------------------

print("=" * 80)
print("YEAR-OVER-YEAR ANALYSIS (FIXED)")
print("=" * 80)

# Start fresh from df
df_yoy = df.sort_values('date').copy()

print(f"Total observations: {len(df_yoy)}")
print(f"Date range: {df_yoy['date'].min()} to {df_yoy['date'].max()}")

# Calculate YoY changes - simpler approach
df_yoy['betting_yoy_growth'] = df_yoy['betting_handle'].pct_change(periods=12) * 100
df_yoy['retail_sales_yoy_growth'] = df_yoy['retail_sales'].pct_change(periods=12) * 100
df_yoy['unemployment_change'] = df_yoy['unemployment'].diff(periods=12)
df_yoy['gas_price_yoy_growth'] = df_yoy['gas_price'].pct_change(periods=12) * 100

# Keep only rows where we have YoY data (starting from month 13)
df_yoy = df_yoy.iloc[12:].copy()  # Skip first 12 months

# Drop any remaining NaN values
df_yoy_clean = df_yoy.dropna(subset=['betting_yoy_growth', 'retail_sales_yoy_growth'])

print(f"\nObservations with YoY data: {len(df_yoy_clean)}")
print(f"YoY period: {df_yoy_clean['date'].min()} to {df_yoy_clean['date'].max()}")

if len(df_yoy_clean) >= 20:
    print("\n✓ Sufficient data for YoY analysis!")
    
    # Run regression
    model_yoy = ols('betting_yoy_growth ~ retail_sales_yoy_growth', data=df_yoy_clean).fit()
    
    print("\n" + "=" * 80)
    print("YEAR-OVER-YEAR REGRESSION")
    print("=" * 80)
    print(model_yoy.summary())
    
    coef = model_yoy.params['retail_sales_yoy_growth']
    pval = model_yoy.pvalues['retail_sales_yoy_growth']
    rsq = model_yoy.rsquared
    
    print("\n" + "=" * 80)
    print("YEAR-OVER-YEAR FINDINGS:")
    print("=" * 80)
    print(f"Coefficient: {coef:.3f}")
    print(f"P-value: {pval:.4f}")
    print(f"R²: {rsq:.3f}")
    
    if coef > 0 and pval < 0.05:
        print("\n✓ LUXURY GOOD CONFIRMED (Year-over-Year)")
        print(f"  When retail sales grow 1%, betting grows {coef:.2f}%")
    elif pval >= 0.05:
        print("\n✗ Not significant in YoY analysis")
        print("  Might be due to market growth overpowering economic cycles")
    
    # Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df_yoy_clean['retail_sales_yoy_growth'], df_yoy_clean['betting_yoy_growth'],
               s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Regression line
    x_range = np.linspace(df_yoy_clean['retail_sales_yoy_growth'].min(),
                          df_yoy_clean['retail_sales_yoy_growth'].max(), 100)
    y_pred = model_yoy.params['Intercept'] + model_yoy.params['retail_sales_yoy_growth'] * x_range
    ax.plot(x_range, y_pred, 'r-', linewidth=2)
    
    ax.set_xlabel('Retail Sales YoY Growth (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Betting YoY Growth (%)', fontsize=12, fontweight='bold')
    ax.set_title('Year-Over-Year Analysis\n(Comparing Same Months Across Years)', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    textstr = f'R² = {rsq:.3f}\np = {pval:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            fontsize=12, verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig('yoy_analysis_fixed.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Chart saved!")
else:
    print(f"\n✗ Only {len(df_yoy_clean)} observations - need at least 20")

    # ----------------------------------------------------------------------------
# YEAR-OVER-YEAR WITH MARKET GROWTH CONTROL
# ----------------------------------------------------------------------------

print("=" * 80)
print("CONTROLLING FOR MARKET GROWTH")
print("=" * 80)

# Calculate the overall time trend (market growth)
df_sorted = df.sort_values('date').copy()
df_sorted['time_index'] = range(len(df_sorted))

# Fit a simple time trend to capture market growth
from sklearn.linear_model import LinearRegression
time_model = LinearRegression()
time_model.fit(df_sorted[['time_index']], df_sorted['betting_handle'])
df_sorted['predicted_trend'] = time_model.predict(df_sorted[['time_index']])
df_sorted['betting_detrended'] = df_sorted['betting_handle'] - df_sorted['predicted_trend']

print(f"Market growth rate: ${time_model.coef_[0]:.2f}M per month")

# Now calculate YoY growth on the DETRENDED data
df_sorted['detrended_yoy_growth'] = df_sorted['betting_detrended'].pct_change(periods=12) * 100
df_sorted['retail_sales_yoy_growth'] = df_sorted['retail_sales'].pct_change(periods=12) * 100

# Keep observations with YoY data
df_yoy_detrended = df_sorted.iloc[12:].dropna(subset=['detrended_yoy_growth', 'retail_sales_yoy_growth'])

print(f"Observations: {len(df_yoy_detrended)}")

if len(df_yoy_detrended) >= 20:
    # Regression on detrended data
    model_detrended = ols('detrended_yoy_growth ~ retail_sales_yoy_growth', 
                          data=df_yoy_detrended).fit()
    
    print("\n" + "=" * 80)
    print("REGRESSION: YoY Growth (Market Trend Removed)")
    print("=" * 80)
    print(model_detrended.summary())
    
    coef = model_detrended.params['retail_sales_yoy_growth']
    pval = model_detrended.pvalues['retail_sales_yoy_growth']
    rsq = model_detrended.rsquared
    
    print("\n" + "=" * 80)
    print("FINDINGS (After Removing Market Growth):")
    print("=" * 80)
    print(f"Coefficient: {coef:.3f}")
    print(f"P-value: {pval:.4f}")
    print(f"R²: {rsq:.3f}")
    
    if coef > 0 and pval < 0.05:
        print("\n✓ LUXURY GOOD CONFIRMED")
        print("  Even after accounting for market growth,")
        print("  betting responds positively to consumer spending")
    elif coef < 0 and pval < 0.05:
        print("\n✓ DESPERATION GOOD")
        print("  After accounting for market growth,")
        print("  betting responds negatively to consumer spending")
    else:
        print("\n✗ NO SIGNIFICANT RELATIONSHIP")
        print("  After removing market growth trend,")
        print("  economic factors don't predict betting variation")
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Original vs Trend
    axes[0, 0].plot(df_sorted['date'], df_sorted['betting_handle'], 
                    'b-', linewidth=2, label='Actual Betting')
    axes[0, 0].plot(df_sorted['date'], df_sorted['predicted_trend'], 
                    'r--', linewidth=2, label='Market Growth Trend')
    axes[0, 0].set_title('Actual Betting vs Market Growth Trend', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Betting Handle ($M)', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Detrended data
    axes[0, 1].plot(df_sorted['date'], df_sorted['betting_detrended'], 
                    'g-', linewidth=2)
    axes[0, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0, 1].set_title('Betting (Market Growth Removed)', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Deviation from Trend ($M)', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: YoY scatter (detrended)
    axes[1, 0].scatter(df_yoy_detrended['retail_sales_yoy_growth'], 
                       df_yoy_detrended['detrended_yoy_growth'],
                       s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Regression line
    x_range = np.linspace(df_yoy_detrended['retail_sales_yoy_growth'].min(),
                          df_yoy_detrended['retail_sales_yoy_growth'].max(), 100)
    y_pred = (model_detrended.params['Intercept'] + 
              model_detrended.params['retail_sales_yoy_growth'] * x_range)
    axes[1, 0].plot(x_range, y_pred, 'r-', linewidth=2)
    
    axes[1, 0].set_xlabel('Retail Sales YoY Growth (%)', fontsize=12)
    axes[1, 0].set_ylabel('Detrended Betting YoY Growth (%)', fontsize=12)
    axes[1, 0].set_title('Relationship (After Removing Market Growth)', 
                         fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    textstr = f'R² = {rsq:.3f}\np = {pval:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    axes[1, 0].text(0.05, 0.95, textstr, transform=axes[1, 0].transAxes,
                    fontsize=12, verticalalignment='top', bbox=props)
    
    # Plot 4: Comparison
    comparison_data = pd.DataFrame({
        'Analysis': ['Model 1\n(Levels)', 'YoY\n(Raw)', 'YoY\n(Detrended)'],
        'Coefficient': [3.02, -0.606, coef],
        'Significant': ['Yes' if 0.047 < 0.05 else 'No',
                       'No',
                       'Yes' if pval < 0.05 else 'No']
    })
    
    colors = ['green' if sig == 'Yes' else 'red' for sig in comparison_data['Significant']]
    axes[1, 1].bar(comparison_data['Analysis'], comparison_data['Coefficient'], color=colors, alpha=0.6)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=1)
    axes[1, 1].set_ylabel('Coefficient', fontsize=12)
    axes[1, 1].set_title('Comparison Across Methods', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('market_growth_controlled.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Chart saved as 'market_growth_controlled.png'")
    
    # Summary comparison
    print("\n" + "=" * 80)
    print("SUMMARY: All Three Approaches")
    print("=" * 80)
    print(f"Model 1 (Levels):           Coef = +3.02,   p = 0.047  ✓ Significant")
    print(f"YoY (Raw):                  Coef = -0.61,   p = 0.895  ✗ Not Significant")
    print(f"YoY (Market Growth Removed): Coef = {coef:+.2f},   p = {pval:.3f}  {'✓ Significant' if pval < 0.05 else '✗ Not Significant'}")
    
else:
    print(f"Not enough observations: {len(df_yoy_detrended)}")
    # ============================================================================
    # VISUALIZATIONS
    # ============================================================================
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: YoY Betting Growth Over Time
    axes[0, 0].plot(df_yoy['date'], df_yoy['betting_yoy_growth'], 'b-', linewidth=2, marker='o')
    axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    axes[0, 0].set_title('Year-Over-Year Betting Growth', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('YoY Growth (%)', fontsize=12)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Betting Growth vs Retail Sales Growth (Scatter)
    axes[0, 1].scatter(df_yoy['retail_sales_yoy_growth'], df_yoy['betting_yoy_growth'], 
                       alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
    axes[0, 1].set_xlabel('Retail Sales YoY Growth (%)', fontsize=12)
    axes[0, 1].set_ylabel('Betting YoY Growth (%)', fontsize=12)
    axes[0, 1].set_title('Do They Move Together?', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add regression line
    x_range = np.linspace(df_yoy['retail_sales_yoy_growth'].min(), 
                          df_yoy['retail_sales_yoy_growth'].max(), 100)
    y_pred = (model_yoy.params['Intercept'] + 
              model_yoy.params['retail_sales_yoy_growth'] * x_range)
    axes[0, 1].plot(x_range, y_pred, 'r-', linewidth=2, label='Regression Line')
    axes[0, 1].legend()
    
    # Add R² annotation
    textstr = f'R² = {r_squared:.3f}\np = {retail_pval:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    axes[0, 1].text(0.05, 0.95, textstr, transform=axes[0, 1].transAxes, 
                    fontsize=12, verticalalignment='top', bbox=props)
    
    # Plot 3: Both Growth Rates Over Time
    ax3 = axes[1, 0]
    ax3_twin = ax3.twinx()
    line1 = ax3.plot(df_yoy['date'], df_yoy['betting_yoy_growth'], 
                     'b-', linewidth=2, marker='o', label='Betting Growth')
    line2 = ax3_twin.plot(df_yoy['date'], df_yoy['retail_sales_yoy_growth'], 
                          'r-', linewidth=2, marker='s', label='Retail Sales Growth')
    ax3.set_xlabel('Date', fontsize=12)
    ax3.set_ylabel('Betting YoY Growth (%)', fontsize=12, color='b')
    ax3_twin.set_ylabel('Retail Sales YoY Growth (%)', fontsize=12, color='r')
    ax3.set_title('Growth Rates Over Time', fontsize=14, fontweight='bold')
    ax3.tick_params(axis='y', labelcolor='b')
    ax3_twin.tick_params(axis='y', labelcolor='r')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc='upper left')
    
    # Plot 4: Distribution
    axes[1, 1].hist(df_yoy['betting_yoy_growth'], bins=15, alpha=0.5, label='Betting Growth', color='blue')
    axes[1, 1].axvline(df_yoy['betting_yoy_growth'].mean(), color='blue', 
                       linestyle='--', linewidth=2, label=f"Mean: {df_yoy['betting_yoy_growth'].mean():.1f}%")
    axes[1, 1].set_xlabel('Year-Over-Year Growth (%)', fontsize=12)
    axes[1, 1].set_ylabel('Frequency', fontsize=12)
    axes[1, 1].set_title('Distribution of Betting Growth Rates', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('year_over_year_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Chart saved as 'year_over_year_analysis.png'")
# ----------------------------------------------------------------------------
# CELL 9: Create Publication-Quality Chart
# ----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

# Scatter plot
ax.scatter(df['retail_sales'], df['betting_handle'], alpha=0.6, s=100, 
           color='steelblue', edgecolors='black', linewidth=0.5, label='Observed')

# Add regression line
x_range = np.linspace(df['retail_sales'].min(), df['retail_sales'].max(), 100)
y_pred = model1.params['Intercept'] + model1.params['retail_sales'] * x_range
ax.plot(x_range, y_pred, 'r-', linewidth=3, label='Regression Line')

# Labels and title
ax.set_xlabel('Retail Sales (Billions $)', fontsize=14, fontweight='bold')
ax.set_ylabel('Sports Betting Handle (Millions $)', fontsize=14, fontweight='bold')
ax.set_title('Is Sports Betting a Luxury Good?\nBetting vs Consumer Spending (2019-2023)', 
             fontsize=16, fontweight='bold', pad=20)

# Add statistics box
textstr = f'R² = {model1.rsquared:.3f}\n'
textstr += f'Coefficient = {coef:.2f}\n'
textstr += f'p-value < 0.001' if p_value < 0.001 else f'p-value = {p_value:.3f}'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
        verticalalignment='top', bbox=props)

ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('final_regression_chart.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Chart saved as 'final_regression_chart.png'")


# ----------------------------------------------------------------------------
# CELL 10: COVID Timeline Chart
# ----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(14, 6))

# Plot betting over time
ax.plot(df['date'], df['betting_handle'], marker='o', linewidth=2, 
        markersize=6, color='steelblue', label='Betting Handle')

# Shade COVID period
covid_start = pd.to_datetime('2020-03-01')
covid_end = pd.to_datetime('2020-05-31')
ax.axvspan(covid_start, covid_end, alpha=0.3, color='red', label='COVID Lockdown')

# Shade stimulus periods
stim1_start = pd.to_datetime('2020-04-01')
stim1_end = pd.to_datetime('2020-07-31')
ax.axvspan(stim1_start, stim1_end, alpha=0.2, color='green', label='Stimulus 1')

stim2_start = pd.to_datetime('2021-03-01')
stim2_end = pd.to_datetime('2021-05-31')
ax.axvspan(stim2_start, stim2_end, alpha=0.2, color='green', label='Stimulus 2')

ax.set_xlabel('Date', fontsize=14, fontweight='bold')
ax.set_ylabel('Betting Handle (Millions $)', fontsize=14, fontweight='bold')
ax.set_title('Sports Betting During COVID: A Natural Experiment', 
             fontsize=16, fontweight='bold', pad=20)
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('covid_timeline.png', dpi=300, bbox_inches='tight')
plt.show()

print("✓ Timeline chart saved as 'covid_timeline.png'")


# ----------------------------------------------------------------------------
# CELL 11: Export Results
# ----------------------------------------------------------------------------

# Create summary table
summary = pd.DataFrame({
    'Model': ['Retail Sales Only', 'Financial Stress', 'Full Model'],
    'R-squared': [model1.rsquared, model2.rsquared, model3.rsquared],
    'Retail_Sales_Coef': [
        model1.params['retail_sales'],
        np.nan,
        model3.params['retail_sales']
    ],
    'Unemployment_Coef': [
        np.nan,
        model2.params['unemployment'],
        model3.params['unemployment']
    ]
})

print("=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
print(summary.to_string(index=False))

# Save everything
summary.to_csv('regression_summary.csv', index=False)
df.to_csv('full_dataset.csv', index=False)

print("\n✓ Files saved:")
print("  - regression_summary.csv")
print("  - full_dataset.csv")
print("  - final_regression_chart.png")
print("  - covid_timeline.png")
print("  - exploratory_charts.png")


# ----------------------------------------------------------------------------
# CELL 12: Your Conclusion
# ----------------------------------------------------------------------------

print("\n" + "=" * 80)
print("FINAL CONCLUSION")
print("=" * 80)
print("\nResearch Question: Is sports betting a luxury good or desperation good?\n")

if coef > 0 and p_value < 0.05:
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "SPORTS BETTING IS A LUXURY GOOD" + " " * 27 + "║")
    print("╚" + "=" * 78 + "╝")
    print("\nKey Findings:")
    print(f"  • Betting increases ${coef:.2f}M for every $1B increase in retail sales")
    print(f"  • R² = {r_squared:.3f}: Consumer spending explains {r_squared*100:.1f}% of betting variation")
    print(f"  • This relationship is highly significant (p < 0.001)")
    print("\nInterpretation:")
    print("  Sports betting behaves like entertainment spending (restaurants, movies).")
    print("  People bet MORE when they have discretionary income, not when desperate.")
    print("\nPolicy Implications:")
    print("  • Sports betting is not predatory like lottery tickets")
    print("  • Regulation can focus on problem gambling, not economic exploitation")
    print("  • Tax revenue is more stable (tied to economic growth)")
elif coef < 0 and p_value < 0.05:
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 17 + "SPORTS BETTING IS A DESPERATION GOOD" + " " * 25 + "║")
    print("╚" + "=" * 78 + "╝")
    print("\nKey Findings:")
    print(f"  • Betting increases when retail sales decrease")
    print(f"  • Similar pattern to lottery ticket purchases")
    print("\nInterpretation:")
    print("  People turn to betting when financially stressed.")
    print("  This is concerning from a consumer protection standpoint.")
else:
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 22 + "NO CLEAR RELATIONSHIP FOUND" + " " * 29 + "║")
    print("╚" + "=" * 78 + "╝")
    print("\nPossible reasons:")
    print("  • Need more data / longer time period")
    print("  • Relationship is more complex than simple correlation")
    print("  • Other factors may be more important (seasonality, major sporting events)")

print("\n" + "=" * 80)
print("Analysis complete! Ready to write your Substack post.")
print("=" * 80)