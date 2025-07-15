from config import OUTPUT_FOLDER
import torch
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, average_precision_score

def gbdt_train(target_file, task="binary"):
    # File paths
    base = target_file.split('.')[0]
    X_path = f"{OUTPUT_FOLDER}/train_ready/{base}/X.pt"
    Y_path = f"{OUTPUT_FOLDER}/train_ready/{base}/Y.pt"

    # Load tensors
    X = torch.load(X_path).numpy()
    Y = torch.load(Y_path).numpy()

    # Preprocess labels
    Y = Y.ravel()
    print(f"X shape: {X.shape}, Y shape: {Y.shape}")
    print(f"Task: {task}")

    if task == "binary":
        Y = Y.astype(int)
        assert set(np.unique(Y)) <= {0, 1}, "Y contains values other than 0/1."

        objective = 'binary'
        metric = 'binary_logloss'
        params = {
            'boosting': 'gbdt',
            'objective': objective,
            'metric': metric,
            'learning_rate': 0.01,
            'early_stopping_round': 10,
            'verbosity': 1,
            'max_depth': 10,
            'num_threads': 4,
        }

    elif task == "multiclass":
        Y = Y.astype(int)
        n_classes = len(np.unique(Y))
        objective = 'multiclass'
        metric = 'multi_logloss'
        params = {
            'boosting': 'gbdt',
            'objective': objective,
            'metric': metric,
            'num_class': n_classes,
            'learning_rate': 0.01,
            'early_stopping_round': 10,
            'verbosity': 1,
            'max_depth': 10,
            'num_threads': 4,
        }

    else:
        raise ValueError("task must be 'binary' or 'multiclass'")

    # Train/test split
    x_train, x_val, y_train, y_val = train_test_split(X, Y, test_size=0.2)
    train_data = lgb.Dataset(x_train, label=y_train)
    val_data = lgb.Dataset(x_val, label=y_val)

    # Train model
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=1000
    )

    print(f"Best iteration: {model.best_iteration}")

    # Predict and evaluate
    if task == "binary":
        y_pred_proba = model.predict(x_val)
        y_pred = (y_pred_proba >= 0.5).astype(int)

        f1_macro = f1_score(y_val, y_pred, average='macro')
        f1_weighted = f1_score(y_val, y_pred, average='weighted')
        acc = accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        pr_auc = average_precision_score(y_val, y_pred_proba)

        print(f"F1 (macro): {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"PR AUC: {pr_auc:.4f}")

    elif task == "multiclass":
        y_pred_proba = model.predict(x_val)  # shape (n_samples, n_classes)
        y_pred = y_pred_proba.argmax(axis=1)

        f1_macro = f1_score(y_val, y_pred, average='macro')
        f1_weighted = f1_score(y_val, y_pred, average='weighted')
        acc = accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_proba, multi_class='ovr')
        pr_auc = average_precision_score(
            np.eye(n_classes)[y_val],
            y_pred_proba,
            average='macro'
        )

        print(f"F1 (macro): {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"ROC AUC (OVR): {roc_auc:.4f}")
        print(f"PR AUC: {pr_auc:.4f}")
        
    return f1_macro, f1_weighted, acc, roc_auc, pr_auc
