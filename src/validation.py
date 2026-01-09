import torch
from sklearn.model_selection import KFold
from .model import MLP
from .utils import evaluate_model

def train_one_model(model_class, x_train, y_train, x_val, y_val, hyperparams, seed=None):
    model = model_class(layers=hyperparams['Layers'])
    model.fit(x_train, y_train, steps=hyperparams['steps'], lr=hyperparams['lr'], batch_size=hyperparams['batch_size'], verbose=False)
    accuracy = evaluate_model(model, x_val, y_val)
    return accuracy
        
def cross_validate(x, y, hyperparams, k=5, seed=1):
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    accuracies = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(x)):
        x_train, y_train = x[train_idx], y[train_idx]
        x_val, y_val = x[val_idx], y[val_idx]
        
        accuracy = train_one_model(MLP, x_train, y_train, x_val, y_val, hyperparams, seed=seed)
        accuracies.append(accuracy)
        print(f"Fold {fold + 1}, Accuracy: {accuracy:.4f}")

    return torch.mean(accuracies)

def grid_search(x, y, param_grid, k=5, seed=1):
    results = []

    for hyperparams in param_grid:
        mean_accuracy = cross_validate(x, y, hyperparams, k=k, seed=seed)
        results.append({
            **hyperparams,
            "mean_accuracy": mean_accuracy
        })

    return sorted(results, key=lambda x: x["mean_accuracy"], reverse=True)

