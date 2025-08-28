from models.gbdt import gbdt_train
from models.lr import lr_train
from models.rf import rf_train
from models.adaboost import ada_train
from models.catboost import catboost_train
import sys
import numpy as np

# Log all print output to file
log_file = open("logs/results_inefficacy.log", "w")
sys.stdout = log_file

target_file = "inefficacy.csv"

train_funcs = {
    "GBDT": gbdt_train,
    "Logistic Regression": lr_train,
    "Random Forest": rf_train,
    "AdaBoost": ada_train,
    "CatBoost": catboost_train
}

metrics_names = ["f1_macro", "f1_weighted", "acc", "roc_auc", "pr_auc"]
results = {name: [] for name in train_funcs}

for i in range(3):
    print(f"\n=== Run {i+1} ===")
    for name, func in train_funcs.items():
        print(f"Training {name}...")
        metrics = func(target_file, task="binary")
        print(f"  Results: {dict(zip(metrics_names, [f'{m:.4f}' for m in metrics]))}")
        results[name].append(metrics)

print("\n=== Averaged Results ===")
for name, runs in results.items():
    runs_np = np.array(runs)
    mean = runs_np.mean(axis=0)
    std = runs_np.std(axis=0)
    print(f"\n{name}:")
    for i in range(len(metrics_names)):
        print(f"  {metrics_names[i]}: mean = {mean[i]:.4f}, std = {std[i]:.4f}")

log_file.close()




# target_file = "enrollment.csv"
# gbdt_train(target_file, task="binary")
# lr_train(target_file, task="binary")
# rf_train(target_file, task="binary")
# ada_train(target_file, task="binary")
# catboost_train(target_file, task="binary")


# target_file = "safety.csv"
# gbdt_train(target_file, task="binary")
# lr_train(target_file, task="binary")
# rf_train(target_file, task="binary")
# ada_train(target_file, task="binary")
# catboost_train(target_file, task="binary")


# target_file = "failure_reason.csv"
# gbdt_train(target_file, task="multiclass")
# lr_train(target_file, task="multiclass")
# rf_train(target_file, task="multiclass")
# ada_train(target_file, task="multiclass")
# catboost_train(target_file, task="multiclass")