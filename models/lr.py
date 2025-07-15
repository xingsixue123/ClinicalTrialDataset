from config import OUTPUT_FOLDER
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, average_precision_score

def lr_train(target_file, task='binary'):
    # Load paths
    base = target_file.split('.')[0]
    X = torch.load(f"{OUTPUT_FOLDER}/train_ready/{base}/X.pt").numpy()
    Y = torch.load(f"{OUTPUT_FOLDER}/train_ready/{base}/Y.pt").numpy()

    # For binary, ensure 1D and float
    if task == 'binary':
        Y = Y.astype(float).ravel()
        assert set(np.unique(Y)) <= {0, 1}, "Target must be binary (0/1)."

    # For multiclass, ensure integer and 1D
    elif task == 'multiclass':
        Y = Y.astype(int).ravel()

    else:
        raise ValueError("Task must be either 'binary' or 'multiclass'")

    print(f"X shape: {X.shape}, Y shape: {Y.shape}")

    # Split
    x_train, x_val, y_train, y_val = train_test_split(X, Y, test_size=0.2)

    # Train linear regression
    model = LinearRegression()
    model.fit(x_train, y_train)

    # Predict
    y_pred_raw = model.predict(x_val)

    if task == 'binary':
        y_pred = (y_pred_raw >= 0.5).astype(int)
        f1_macro = f1_score(y_val, y_pred, average='macro')
        f1_weighted = f1_score(y_val, y_pred, average='weighted')
        acc = accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_raw)
        pr_auc = average_precision_score(y_val, y_pred_raw)

        print(f"F1 (macro): {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"PR AUC: {pr_auc:.4f}")

    elif task == 'multiclass':
        n_labels = len(np.unique(Y))
        y_pred = np.clip(np.round(y_pred_raw), 0, n_labels - 1).astype(int)

        f1_macro = f1_score(y_val, y_pred, average='macro')
        f1_weighted = f1_score(y_val, y_pred, average='weighted')
        acc = accuracy_score(y_val, y_pred)
        roc_auc = 0
        pr_auc = 0

        print(f"F1 (macro): {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Accuracy: {acc:.4f}")
        
        # roc_auc and pr_auc not meaningful for regression→multiclass conversion

    return f1_macro, f1_weighted, acc, roc_auc, pr_auc