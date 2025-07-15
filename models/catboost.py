from config import OUTPUT_FOLDER
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, average_precision_score
from catboost import CatBoostClassifier, Pool

def catboost_train(target_file, task="binary"):
    # File paths
    base = target_file.split('.')[0]
    X_path = f"{OUTPUT_FOLDER}/train_ready/{base}/X.pt"
    Y_path = f"{OUTPUT_FOLDER}/train_ready/{base}/Y.pt"

    # Load tensors
    X = torch.load(X_path).numpy()
    Y = torch.load(Y_path).numpy().ravel()

    print(f"X shape: {X.shape}, Y shape: {Y.shape}")
    print(f"Task: {task}")

    # Train/test split
    x_train, x_val, y_train, y_val = train_test_split(X, Y, test_size=0.2)

    if task == "binary":
        model = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            eval_metric='AUC',
            loss_function='Logloss',
            verbose=False
        )
    elif task == "multiclass":
        num_classes = len(np.unique(Y))
        model = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            eval_metric='MultiClass',
            loss_function='MultiClass',
            classes_count=num_classes,
            verbose=False,
        )
    else:
        raise ValueError("task must be 'binary' or 'multiclass'")

    # Fit model
    train_pool = Pool(x_train, label=y_train)
    val_pool = Pool(x_val, label=y_val)
    model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=20, verbose=False)

    print(f"Best iteration: {model.get_best_iteration()}")

    # Predict
    if task == "binary":
        y_pred_proba = model.predict_proba(x_val)[:, 1]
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
        y_pred_proba = model.predict_proba(x_val)
        y_pred = np.argmax(y_pred_proba, axis=1)

        from sklearn.preprocessing import label_binarize
        y_val_binarized = label_binarize(y_val, classes=np.arange(y_pred_proba.shape[1]))

        f1_macro = f1_score(y_val, y_pred, average='macro')
        f1_weighted = f1_score(y_val, y_pred, average='weighted')
        acc = accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val_binarized, y_pred_proba, multi_class='ovr')
        pr_auc = average_precision_score(y_val_binarized, y_pred_proba, average='macro')

        print(f"F1 (macro): {f1_macro:.4f}")
        print(f"F1 (weighted): {f1_weighted:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"ROC AUC (OVR): {roc_auc:.4f}")
        print(f"PR AUC: {pr_auc:.4f}")

    return f1_macro, f1_weighted, acc, roc_auc, pr_auc