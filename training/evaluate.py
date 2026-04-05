# Copyright (c) 2026 cris112212. MIT License — see LICENSE.
"""Evaluate detection model performance with precision, recall, F1, and ROC metrics.

Parses a structured results file containing per-folder detection outcomes
(right/wrong/miss) and computes accuracy at various confidence thresholds,
ROC curves, precision-recall curves, and the optimal operating threshold.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc, f1_score, confusion_matrix, average_precision_score


def parse_data_file(filename):
    """Parse a structured detection results file into per-folder groups."""
    with open(filename, 'r') as file:
        lines = file.readlines()

    data = []
    current_folder = None

    for line in lines:
        line = line.strip()
        if line.startswith("Folder"):
            current_folder = []
            data.append(current_folder)
        elif line:
            current_folder.append(line)

    return data


def flatten_data(data):
    """Flatten nested folder data into a single list."""
    return [item for sublist in data for item in sublist]


def evaluate(results_file):
    """Run full evaluation pipeline on the results file."""
    data = parse_data_file(results_file)
    all_folders = flatten_data(data)

    right_values = [item for item in all_folders if "right" in item]
    wrong_values = [item for item in all_folders if "wrong" in item]
    miss_values = [item for item in all_folders if "miss" in item]

    right_values_numeric = [float(item.split()[0]) for item in right_values]
    wrong_values_numeric = [float(item.split()[0]) for item in wrong_values]

    confidences = right_values_numeric + wrong_values_numeric
    labels = [1] * len(right_values_numeric) + [0] * len(wrong_values_numeric)

    thresholds = np.arange(0.00, 1.00, 0.01)
    tp_counts, fp_counts, fn_counts, tn_counts = [], [], [], []
    precisions_list, recalls_list, accuracies = [], [], []

    for threshold in thresholds:
        predicted_right = np.array(confidences) >= threshold
        tp = np.sum(predicted_right & (np.array(labels) == 1))
        fp = np.sum(predicted_right & (np.array(labels) == 0))
        fn = np.sum(~predicted_right & (np.array(labels) == 1)) + len(miss_values)
        tn = np.sum(~predicted_right & (np.array(labels) == 0))

        tp_counts.append(tp)
        fp_counts.append(fp)
        fn_counts.append(fn)
        tn_counts.append(tn)

        precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
        recall = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        precisions_list.append(precision)
        recalls_list.append(recall)

        accuracy = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float('nan')
        accuracies.append(accuracy)

    best_idx = np.argmax(accuracies)
    best_threshold = thresholds[best_idx]
    best_accuracy = accuracies[best_idx]

    print(f"Total number of values: {len(all_folders)}")
    print(f"Number of true positive predictions: {len(right_values)}")
    print(f"Number of false positive predictions: {len(wrong_values)}")
    print(f"Number of misses: {len(miss_values)}")
    print(f"Threshold with highest accuracy: {best_threshold:.2f}")
    print(f"Accuracy at best threshold: {best_accuracy:.4f}")
    print(f"True positives at best threshold: {tp_counts[best_idx]}")
    print(f"False positives at best threshold: {fp_counts[best_idx]}")

    initial_tp = tp_counts[0]
    initial_fp = fp_counts[0]

    print("\nAccuracies at each threshold:")
    for i, (threshold, accuracy) in enumerate(zip(thresholds, accuracies)):
        tp = tp_counts[i]
        fp = fp_counts[i]
        right_removed = initial_tp - tp
        wrong_removed = initial_fp - fp
        print(f"Threshold {threshold:.2f}: {accuracy:.4f} - Right: {tp}, Wrong: {fp}, "
              f"Right Removed: {right_removed}, Wrong Removed: {wrong_removed}")

    # ROC curve
    fpr, tpr, _ = roc_curve(labels, confidences)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(labels, confidences)

    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.show()

    # F1 and confusion matrix
    best_precision = precisions_list[best_idx]
    best_recall = recalls_list[best_idx]
    print(f"\nBest Threshold: {best_threshold:.2f}")
    print(f"Precision at Best Threshold: {best_precision:.4f}")
    print(f"Recall at Best Threshold: {best_recall:.4f}")

    best_predictions = np.array(confidences) >= best_threshold
    adjusted_labels = labels + [1] * len(miss_values)
    adjusted_predictions = best_predictions.tolist() + [0] * len(miss_values)

    f1 = f1_score(adjusted_labels, adjusted_predictions)
    cm = confusion_matrix(adjusted_labels, adjusted_predictions)
    print(f"F1 Score at Best Threshold: {f1:.4f}")
    print("Confusion Matrix at Best Threshold:")
    print(cm)

    # Average Precision
    ap = average_precision_score(adjusted_labels, confidences + [0] * len(miss_values))
    print(f"Average Precision: {ap:.4f}")

    plt.figure()
    plt.step(recall, precision, color='b', alpha=0.2, where='post')
    plt.fill_between(recall, precision, step='post', alpha=0.2, color='b')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.title(f'Precision-Recall curve: AP={ap:0.2f}')
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate detection model performance')
    parser.add_argument('--results', required=True, help='Path to structured results file')
    args = parser.parse_args()

    evaluate(args.results)