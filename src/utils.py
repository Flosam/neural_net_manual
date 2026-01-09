import torch
import matplotlib.pyplot as plt

## Accuracy calculation
def calculate_accuracy(y_pred, y_true):
    # Compare predicted indices with actual indices
    return torch.sum(y_pred==y_true).float() / len(y_true)

@torch.no_grad()
def evaluate_model(model, data_x, data_y):
    preds = model.predict(data_x)
    classes = torch.argmax(preds, dim=1)
    accuracy = calculate_accuracy(classes, data_y)
    return accuracy

@torch.no_grad()    
def accuracy_epochs(model, data_x, data_y, epochs, lr, batch_size):
    accuracies = []
    for epoch in epochs:
        temp_model = model.fit(data_x, data_y, steps=epoch, lr=lr, batch_size=batch_size, verbose=False)
        acc = evaluate_model(temp_model, data_x, data_y)
        accuracies.append(acc.item())
    return accuracies


## Plotting functions
def plot_accuracies(exogs, exog_label, accuracies):
    plt.plot(exogs, accuracies, marker='o')
    plt.xlabel(exog_label)
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy over ' + exog_label)
    plt.grid(True)
    plt.savefig('plots/accuracy_over_' + exog_label + '.png')
    plt.show()