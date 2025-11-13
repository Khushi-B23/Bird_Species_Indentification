import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

# Scikit-learn imports
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# --- A. SETUP AND DATA PREPARATION ---

# Suppress all warnings for a clean output
warnings.filterwarnings('ignore')

# --- 1. Load All Available Data for Feature Engineering ---
print("--- Step 1: Loading All Available Data for Feature Engineering ---")
try:
    df = pd.read_csv('cub_200_2011_all_features.csv')
    # Load the MTurk part clicks for our new feature
    part_clicks = pd.read_csv('./CUB_200_2011/CUB_200_2011/parts/part_click_locs.txt', delim_whitespace=True, names=['image_id', 'part_id', 'x', 'y', 'visible', 'time'])
except FileNotFoundError:
    print("Error: Make sure all necessary dataset files are available.")
    exit()

# --- 2. Advanced Feature Engineering ---
print("--- Step 2: Engineering New 'Part Ambiguity' and Geometric Features ---")

# a) NEW: Calculate "Part Ambiguity Score"
# We calculate the standard deviation of clicks for each part on each image.
part_ambiguity = part_clicks.groupby(['image_id', 'part_id'])[['x', 'y']].std().mean(axis=1).unstack()
part_ambiguity.columns = [f'part_{i}_ambiguity' for i in range(1, 16)]
df = df.merge(part_ambiguity, on='image_id', how='left')

# b) Geometric Feature Engineering (as before)
df['bbox_area'] = df['width'] * df['height']
df['bbox_center_x'] = df['x'] + df['width'] / 2
df['bbox_center_y'] = df['y'] + df['height'] / 2
for i in range(1, 16):
    df[f'part_{i}_x_rel'] = (df[f'part_{i}_x'] - df['bbox_center_x']) / df['width']
    df[f'part_{i}_y_rel'] = (df[f'part_{i}_y'] - df['bbox_center_y']) / df['height']
df['dist_eye_beak'] = np.sqrt((df['part_5_x'] - df['part_2_x'])**2 + (df['part_5_y'] - df['part_2_y'])**2)
df['bbox_diag'] = np.sqrt(df['width']**2 + df['height']**2)
df['dist_eye_beak_norm'] = df['dist_eye_beak'] / df['bbox_diag']

# --- 3. Define Final Feature Set and Prepare for Modeling ---
print("--- Step 3: Preparing Final Enriched Feature Set ---")
original_feature_cols = [col for col in df.columns if col.startswith('attr_')]
geometric_cols = ['bbox_area', 'dist_eye_beak_norm'] + [col for col in df.columns if '_rel' in col]
ambiguity_cols = [col for col in df.columns if '_ambiguity' in col]
enriched_cols = original_feature_cols + geometric_cols + ambiguity_cols

X = df[enriched_cols].fillna(0)
y = df['class_id']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Preprocessing: Use PowerTransformer for non-Gaussian data, then scale.
# This can help models like Naive Bayes that assume normally distributed data.
pt = PowerTransformer()
X_train_transformed = pt.fit_transform(X_train)
X_test_transformed = pt.transform(X_test)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_transformed)
X_test_scaled = scaler.transform(X_test_transformed)
print(f"Enriched feature set created with {X.shape[1]} features.\n")

# --- B. FOCUSED MODEL OPTIMIZATION ---
print("--- Step 4: Systematically Tuning Key Models with GridSearchCV ---")
print("This will take a significant amount of time...")

models_to_tune = {
    "Naive Bayes": {"model": GaussianNB(), "params": {'var_smoothing': [1e-9, 1e-8, 1e-7]}},
    "Logistic Regression": {"model": LogisticRegression(solver='liblinear', multi_class='ovr', random_state=42), "params": {'C': [1, 10, 50], 'penalty': ['l1', 'l2']}},
    "SVM (RBF)": {"model": SVC(kernel='rbf', probability=True, random_state=42), "params": {'C': [10, 50], 'gamma': ['scale']}},
    "Random Forest": {"model": RandomForestClassifier(random_state=42), "params": {'n_estimators': [300], 'max_depth': [30], 'min_samples_leaf': [3]}},
    "Neural Network": {"model": MLPClassifier(max_iter=500, random_state=42, early_stopping=True), "params": {'hidden_layer_sizes': [(100,), (100, 50)], 'alpha': [0.001, 0.01]}}
}

best_estimators = {}
for name, config in models_to_tune.items():
    print(f"\nTuning {name}...")
    # Tree-based models are robust to scaling, but others require it.
    X_train_data = X_train_scaled if name != "Random Forest" else X_train
    grid_search = GridSearchCV(config["model"], config["params"], cv=3, n_jobs=-1, verbose=2, scoring='accuracy')
    grid_search.fit(X_train_data, y_train)
    best_estimators[name] = grid_search.best_estimator_
    print(f"Best CV Score for {name}: {grid_search.best_score_:.2%}")

# --- 5. Final Evaluation ---
print("\n--- Step 5: Evaluating Final Tuned Models on the Test Set ---")
final_results = {}
for name, model in best_estimators.items():
    X_test_data = X_test_scaled if name != "Random Forest" else X_test
    acc = accuracy_score(y_test, model.predict(X_test_data)) * 100
    final_results[name] = acc

print("\n--- FINAL RESULTS ---")
results_df = pd.DataFrame(final_results.items(), columns=['Method', 'Final Testing Accuracy'])
print(results_df.round(2).sort_values(by='Final Testing Accuracy', ascending=False))

# --- 6. Generate Final Plot ---
print("\n--- Step 6: Generating Final Plot ---")
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(10, 7))

results_df = results_df.sort_values(by='Final Testing Accuracy', ascending=False)

bars = ax.bar(
    results_df['Method'],
    results_df['Final Testing Accuracy'],
    color=['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974']
)

ax.set_ylabel('Final Testing Accuracy (%)', fontweight='bold')
ax.set_title('Performance of Optimized Models with Enriched Features', fontsize=16, fontweight='bold')
ax.set_ylim(0, max(results_df['Final Testing Accuracy']) * 1.2)

# ✅ Corrected rotation and alignment
plt.xticks(rotation=45, ha='right')

# Annotate each bar with its value
for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, yval + 1, f'{yval:.1f}%', 
            ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('final_optimized_models.png')
print("\n✅ Saved 'final_optimized_models.png' successfully!")
plt.show()