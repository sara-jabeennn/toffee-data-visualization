import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.gridspec import GridSpec

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

# Load the data
df = pd.read_csv('/mnt/user-data/uploads/toffee-data.csv')

# Display basic info
print("Dataset Shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nBasic statistics:")
print(df.describe())

# Create a comprehensive figure with multiple subplots
fig = plt.figure(figsize=(20, 24))
gs = GridSpec(6, 2, figure=fig, hspace=0.4, wspace=0.3)

# ============================================================================
# 1. PAIR PLOT: Relationships of sugar%, price%, and win% by chocolate presence
# ============================================================================
print("\n=== Creating Pair Plot ===")
ax1 = fig.add_subplot(gs[0:2, :])

# Create subset with only needed columns
plot_data = df[['sugarpercent', 'pricepercent', 'winpercent', 'chocolate']].copy()
plot_data['chocolate'] = plot_data['chocolate'].map({0: 'No Chocolate', 1: 'Chocolate'})

# Create pair plot using seaborn
g = sns.pairplot(plot_data, hue='chocolate', palette=['#FF6B6B', '#4ECDC4'], 
                 plot_kws={'alpha': 0.6, 's': 50}, diag_kind='kde')
g.fig.suptitle('Pair Plot: Sugar%, Price%, and Win% by Chocolate Presence', 
               y=1.02, fontsize=16, fontweight='bold')
plt.savefig('/mnt/user-data/outputs/1_pairplot.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 2. COMPARISON: Sugar Percentage vs Price Percentage
# ============================================================================
print("=== Creating Sugar vs Price Comparison ===")
fig2 = plt.figure(figsize=(12, 6))
ax2 = fig2.add_subplot(111)

scatter = ax2.scatter(df['sugarpercent'], df['pricepercent'], 
                     c=df['winpercent'], cmap='YlOrRd', 
                     s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
ax2.set_xlabel('Sugar Percent', fontsize=12, fontweight='bold')
ax2.set_ylabel('Price Percent', fontsize=12, fontweight='bold')
ax2.set_title('Sugar Percentage vs Price Percentage\n(Color represents Win Percentage)', 
              fontsize=14, fontweight='bold')
cbar = plt.colorbar(scatter, ax=ax2)
cbar.set_label('Win Percent', fontsize=11)
ax2.grid(True, alpha=0.3)

# Add correlation coefficient
corr = df['sugarpercent'].corr(df['pricepercent'])
ax2.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
         transform=ax2.transAxes, fontsize=11,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/2_sugar_vs_price.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 3. WHICH TYPE OF TOFFEE HAS HIGHER SUGAR CONTENT?
# ============================================================================
print("=== Analyzing Sugar Content by Toffee Type ===")
fig3 = plt.figure(figsize=(14, 8))
ax3 = fig3.add_subplot(111)

# Calculate average sugar content for each characteristic
characteristics = ['chocolate', 'fruity', 'caramel', 'peanutyalmondy', 
                   'nougat', 'crispedricewafer', 'hard', 'bar', 'pluribus']

sugar_by_type = []
labels = []

for char in characteristics:
    avg_sugar_with = df[df[char] == 1]['sugarpercent'].mean()
    avg_sugar_without = df[df[char] == 0]['sugarpercent'].mean()
    sugar_by_type.append([avg_sugar_with, avg_sugar_without])
    labels.append(char.replace('peanutyalmondy', 'peanut/almond').replace('crispedricewafer', 'crisp/rice'))

x = np.arange(len(labels))
width = 0.35

bars1 = ax3.bar(x - width/2, [s[0] for s in sugar_by_type], width, 
                label='With Feature', color='#FF6B6B', alpha=0.8)
bars2 = ax3.bar(x + width/2, [s[1] for s in sugar_by_type], width, 
                label='Without Feature', color='#4ECDC4', alpha=0.8)

ax3.set_xlabel('Toffee Characteristics', fontsize=12, fontweight='bold')
ax3.set_ylabel('Average Sugar Percentage', fontsize=12, fontweight='bold')
ax3.set_title('Average Sugar Content by Toffee Type', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(labels, rotation=45, ha='right')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/3_sugar_by_type.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 4. TOP 10 TOFFEES - POWER RANKING
# ============================================================================
print("=== Creating Top 10 Toffees Ranking ===")
fig4 = plt.figure(figsize=(12, 8))
ax4 = fig4.add_subplot(111)

top10 = df.nlargest(10, 'winpercent')[['competitorname', 'winpercent']].sort_values('winpercent')

colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top10)))
bars = ax4.barh(range(len(top10)), top10['winpercent'], color=colors, edgecolor='black', linewidth=0.8)
ax4.set_yticks(range(len(top10)))
ax4.set_yticklabels(top10['competitorname'])
ax4.set_xlabel('Win Percentage', fontsize=12, fontweight='bold')
ax4.set_title('Top 10 Toffees - Power Ranking', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, (idx, row) in enumerate(top10.iterrows()):
    ax4.text(row['winpercent'] + 0.5, i, f"{row['winpercent']:.2f}%", 
             va='center', fontsize=10, fontweight='bold')

# Highlight the winner
winner = df.loc[df['winpercent'].idxmax(), 'competitorname']
ax4.text(0.5, 0.98, f"🏆 WINNER: {winner}", 
         transform=ax4.transAxes, fontsize=13, fontweight='bold',
         ha='center', va='top',
         bbox=dict(boxstyle='round', facecolor='gold', alpha=0.8))

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/4_top10_ranking.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\n🏆 Power Ranking Winner: {winner} with {df['winpercent'].max():.2f}% win rate")

# ============================================================================
# 5. CORRELATIONS: Characteristics vs Popularity (Win Percent)
# ============================================================================
print("=== Analyzing Correlations with Win Percentage ===")
fig5 = plt.figure(figsize=(12, 8))
ax5 = fig5.add_subplot(111)

# Calculate correlations with winpercent
correlations = {}
all_features = ['chocolate', 'fruity', 'caramel', 'peanutyalmondy', 
                'nougat', 'crispedricewafer', 'hard', 'bar', 'pluribus',
                'sugarpercent', 'pricepercent']

for feature in all_features:
    correlations[feature] = df[feature].corr(df['winpercent'])

# Sort by absolute correlation
sorted_corr = dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

# Create bar chart
features = list(sorted_corr.keys())
corr_values = list(sorted_corr.values())

# Clean up labels
features_clean = [f.replace('peanutyalmondy', 'peanut/almond').replace('crispedricewafer', 'crisp/rice') 
                  for f in features]

colors_corr = ['#2ECC71' if v > 0 else '#E74C3C' for v in corr_values]
bars = ax5.barh(range(len(features)), corr_values, color=colors_corr, alpha=0.7, edgecolor='black')
ax5.set_yticks(range(len(features)))
ax5.set_yticklabels(features_clean)
ax5.set_xlabel('Correlation with Win Percentage', fontsize=12, fontweight='bold')
ax5.set_title('Feature Correlations with Popularity (Win Percentage)', fontsize=14, fontweight='bold')
ax5.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax5.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, v in enumerate(corr_values):
    ax5.text(v + 0.01 if v > 0 else v - 0.01, i, f'{v:.3f}', 
             va='center', ha='left' if v > 0 else 'right', fontsize=9)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/5_correlations_winpercent.png', dpi=300, bbox_inches='tight')
plt.close()

# Print correlation insights
print("\nCorrelation Insights:")
for feature, corr_val in sorted_corr.items():
    print(f"  {feature:20s}: {corr_val:+.3f}")

# ============================================================================
# 6. CORRELATION HEATMAP: All Features with Win Percent
# ============================================================================
print("=== Creating Correlation Heatmap ===")
fig6 = plt.figure(figsize=(14, 10))
ax6 = fig6.add_subplot(111)

# Select relevant columns for correlation
corr_columns = ['chocolate', 'fruity', 'caramel', 'peanutyalmondy', 
                'nougat', 'crispedricewafer', 'hard', 'bar', 'pluribus',
                'sugarpercent', 'pricepercent', 'winpercent']

corr_matrix = df[corr_columns].corr()

# Create heatmap
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            vmin=-1, vmax=1, ax=ax6)

ax6.set_title('Correlation Heatmap: All Features with Win Percent', 
              fontsize=14, fontweight='bold', pad=20)

# Highlight winpercent column/row
for i, label in enumerate(ax6.get_xticklabels()):
    if 'winpercent' in label.get_text():
        label.set_color('red')
        label.set_weight('bold')
for i, label in enumerate(ax6.get_yticklabels()):
    if 'winpercent' in label.get_text():
        label.set_color('red')
        label.set_weight('bold')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/6_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# ============================================================================
# 7. MOST vs LEAST EXPENSIVE TOFFEES
# ============================================================================
print("=== Analyzing Price Range ===")
fig7 = plt.figure(figsize=(14, 10))

# Top 10 most expensive
ax7a = fig7.add_subplot(2, 1, 1)
most_expensive = df.nlargest(10, 'pricepercent')[['competitorname', 'pricepercent']].sort_values('pricepercent')

colors_exp = plt.cm.Reds(np.linspace(0.4, 0.9, len(most_expensive)))
bars1 = ax7a.barh(range(len(most_expensive)), most_expensive['pricepercent'], 
                  color=colors_exp, edgecolor='black', linewidth=0.8)
ax7a.set_yticks(range(len(most_expensive)))
ax7a.set_yticklabels(most_expensive['competitorname'])
ax7a.set_xlabel('Price Percentage', fontsize=11, fontweight='bold')
ax7a.set_title('Top 10 MOST Expensive Toffees', fontsize=13, fontweight='bold')
ax7a.grid(True, alpha=0.3, axis='x')

for i, (idx, row) in enumerate(most_expensive.iterrows()):
    ax7a.text(row['pricepercent'] + 0.01, i, f"{row['pricepercent']:.3f}", 
              va='center', fontsize=9)

# Top 10 least expensive
ax7b = fig7.add_subplot(2, 1, 2)
least_expensive = df.nsmallest(10, 'pricepercent')[['competitorname', 'pricepercent']].sort_values('pricepercent', ascending=False)

colors_cheap = plt.cm.Greens(np.linspace(0.4, 0.9, len(least_expensive)))
bars2 = ax7b.barh(range(len(least_expensive)), least_expensive['pricepercent'], 
                  color=colors_cheap, edgecolor='black', linewidth=0.8)
ax7b.set_yticks(range(len(least_expensive)))
ax7b.set_yticklabels(least_expensive['competitorname'])
ax7b.set_xlabel('Price Percentage', fontsize=11, fontweight='bold')
ax7b.set_title('Top 10 LEAST Expensive Toffees', fontsize=13, fontweight='bold')
ax7b.grid(True, alpha=0.3, axis='x')

for i, (idx, row) in enumerate(least_expensive.iterrows()):
    ax7b.text(row['pricepercent'] + 0.001, i, f"{row['pricepercent']:.3f}", 
              va='center', fontsize=9)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/7_price_extremes.png', dpi=300, bbox_inches='tight')
plt.close()

most_exp = df.loc[df['pricepercent'].idxmax(), 'competitorname']
least_exp = df.loc[df['pricepercent'].idxmin(), 'competitorname']
print(f"\n💰 Most Expensive: {most_exp} ({df['pricepercent'].max():.3f})")
print(f"💵 Least Expensive: {least_exp} ({df['pricepercent'].min():.3f})")

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

print(f"\nTotal Number of Toffees: {len(df)}")
print(f"\nAverage Win Percent: {df['winpercent'].mean():.2f}%")
print(f"Average Sugar Percent: {df['sugarpercent'].mean():.3f}")
print(f"Average Price Percent: {df['pricepercent'].mean():.3f}")

print("\nToffee Type Distribution:")
for char in characteristics:
    count = df[char].sum()
    pct = (count / len(df)) * 100
    print(f"  {char:20s}: {count:2d} ({pct:5.1f}%)")

print("\n" + "="*60)
print("All visualizations saved successfully!")
print("="*60)
print("\nGenerated files:")
print("  1. 1_pairplot.png - Pair plot analysis")
print("  2. 2_sugar_vs_price.png - Sugar vs Price comparison")
print("  3. 3_sugar_by_type.png - Sugar content by type")
print("  4. 4_top10_ranking.png - Top 10 power ranking")
print("  5. 5_correlations_winpercent.png - Feature correlations")
print("  6. 6_correlation_heatmap.png - Full correlation matrix")
print("  7. 7_price_extremes.png - Price analysis")
