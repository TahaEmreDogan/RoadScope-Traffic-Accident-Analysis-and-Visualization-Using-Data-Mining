from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

CLASS_NAMES = ["Ölümlü", "Ağır", "Hafif"]


def evaluate(y, pred):
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "precision": float(p.mean()),
            "recall": float(r.mean()), "macro_f1": float(f.mean()),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
            "classes": [{"name": name, "precision": float(a), "recall": float(b),
                         "f1": float(c), "support": int(d)}
                        for name, a, b, c, d in zip(CLASS_NAMES, p, r, f, support)]}
