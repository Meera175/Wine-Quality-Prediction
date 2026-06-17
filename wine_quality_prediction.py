# ============================================================
#   Wine Quality Prediction
#   Intern    : Meera Rani Jyotishi
#   Intern ID : CITS2078
#   Company   : Codtech IT Solutions Private Limited
#   Domain    : Artificial Intelligence 
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
print("=" * 55)
print("       WINE QUALITY PREDICTION - CODTECH IT")
print("=" * 55)

df = pd.read_csv('winequality-red.csv', sep=';')

print("\n✅ Dataset loaded successfully!")
print(f"   Shape : {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())

# ─────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────
print("\n📊 Dataset Info:")
print(df.info())

print("\n📈 Statistical Summary:")
print(df.describe())

print("\n🔍 Missing Values:")
print(df.isnull().sum())

# Quality distribution
print("\n📌 Quality Value Counts:")
print(df['quality'].value_counts().sort_index())

# ─────────────────────────────────────────
# 3. DATA VISUALIZATION
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Wine Quality - Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Plot 1: Quality distribution
ax1 = axes[0, 0]
df['quality'].value_counts().sort_index().plot(kind='bar', color='steelblue',
                                                edgecolor='black', ax=ax1)
ax1.set_title('Wine Quality Distribution')
ax1.set_xlabel('Quality Score')
ax1.set_ylabel('Count')
ax1.tick_params(axis='x', rotation=0)

# Plot 2: Alcohol vs Quality
ax2 = axes[0, 1]
df.boxplot(column='alcohol', by='quality', ax=ax2, patch_artist=True)
ax2.set_title('Alcohol Content by Quality')
ax2.set_xlabel('Quality Score')
ax2.set_ylabel('Alcohol (%)')
plt.sca(ax2)
plt.title('Alcohol Content by Quality')

# Plot 3: Correlation heatmap
ax3 = axes[1, 0]
corr = df.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, ax=ax3, annot_kws={"size": 7})
ax3.set_title('Feature Correlation Heatmap')

# Plot 4: Volatile acidity vs Quality
ax4 = axes[1, 1]
df.boxplot(column='volatile acidity', by='quality', ax=ax4)
ax4.set_title('Volatile Acidity by Quality')
ax4.set_xlabel('Quality Score')
ax4.set_ylabel('Volatile Acidity')
plt.sca(ax4)
plt.title('Volatile Acidity by Quality')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
print("\n📷 EDA plots saved as 'eda_plots.png'")
plt.show()

# ─────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────
# Convert quality into binary: Good (1) if quality >= 7, else Bad (0)
df['quality_label'] = df['quality'].apply(lambda x: 1 if x >= 7 else 0)

print("\n🏷️  Binary Label Distribution:")
print(df['quality_label'].value_counts())
print("   0 = Bad Quality | 1 = Good Quality")

# Features and Target
X = df.drop(['quality', 'quality_label'], axis=1)
y = df['quality_label']

# ─────────────────────────────────────────
# 5. TRAIN / TEST SPLIT & SCALING
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\n✂️  Train size : {X_train.shape[0]} samples")
print(f"   Test size  : {X_test.shape[0]} samples")

# ─────────────────────────────────────────
# 6. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────
models = {
    'Logistic Regression' : LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest'       : RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM'                 : SVC(kernel='rbf', random_state=42)
}

results = {}

print("\n" + "=" * 55)
print("           MODEL TRAINING & RESULTS")
print("=" * 55)

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print(f"\n🔷 {name}")
    print(f"   Accuracy : {acc * 100:.2f}%")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['Bad Quality', 'Good Quality']))

# ─────────────────────────────────────────
# 7. BEST MODEL — CONFUSION MATRIX
# ─────────────────────────────────────────
best_model_name = max(results, key=results.get)
best_model      = models[best_model_name]
y_pred_best     = best_model.predict(X_test_scaled)

print("=" * 55)
print(f"🏆 Best Model : {best_model_name}")
print(f"   Accuracy  : {results[best_model_name] * 100:.2f}%")
print("=" * 55)

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle('Model Evaluation', fontsize=14, fontweight='bold')

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=['Bad Quality', 'Good Quality'])
disp.plot(ax=axes2[0], colorbar=False, cmap='Blues')
axes2[0].set_title(f'Confusion Matrix\n({best_model_name})')

# Accuracy comparison bar chart
ax_bar = axes2[1]
model_names = list(results.keys())
accuracies  = [v * 100 for v in results.values()]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars = ax_bar.bar(model_names, accuracies, color=colors, edgecolor='black', width=0.5)
ax_bar.set_ylim(60, 100)
ax_bar.set_title('Model Accuracy Comparison')
ax_bar.set_ylabel('Accuracy (%)')
ax_bar.set_xlabel('Model')
for bar, acc in zip(bars, accuracies):
    ax_bar.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')
ax_bar.tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')
print("\n📷 Model evaluation plot saved as 'model_evaluation.png'")
plt.show()

# ─────────────────────────────────────────
# 8. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────
rf_model = models['Random Forest']
feat_imp  = pd.Series(rf_model.feature_importances_, index=X.columns)
feat_imp  = feat_imp.sort_values(ascending=False)

plt.figure(figsize=(10, 6))
feat_imp.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Feature Importance — Random Forest', fontsize=13, fontweight='bold')
plt.ylabel('Importance Score')
plt.xlabel('Features')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
print("📷 Feature importance plot saved as 'feature_importance.png'")
plt.show()

print("\n✅ Wine Quality Prediction — Task 1 Complete!")
print("   Files saved: eda_plots.png | model_evaluation.png | feature_importance.png")
