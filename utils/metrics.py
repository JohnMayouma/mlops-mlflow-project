from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

def compute_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro")

    return accuracy, precision

def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)