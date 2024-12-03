"""
# Author: 
# Modified: 
# ---------------------------------------
# Description: Trainer for ensemble classifier
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import os
import logging
import json
import sys
import datetime
from tqdm.auto import tqdm
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix, roc_curve, roc_auc_score
import seaborn as sns
from .args import Config
from .utils.metric import get_binary_classification_metrics
from .utils.container import CheckpointContainer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    roc_curve,
)
import joblib

logger = logging.getLogger(__name__)


# In train.py

class Trainer:
    def __init__(self, config, valid_dataset, test_dataset, do_train=True):
        self.config = config
        self.valid_dataset = valid_dataset
        self.test_dataset = test_dataset
        self.do_train = do_train
        self.ensemble_method = config.ensemble_method
        self.model = None  # This will hold the ensemble model (if applicable)
        self.best_threshold = 0.5  # Default threshold
        self.best_weights = (0.5, 0.5)  # Default weights for weighted sum

        # Ensure the output directory exists
        self.output_dir = config.output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.metrics = {'valid': [], 'test': []}

    def run(self):
        if self.do_train:
            self.train()
        else:
            self.load_model()

        self.evaluate()

    def train(self):
        X_train = np.array(self.valid_dataset._features)
        y_train = np.array(self.valid_dataset._labels)

        if self.ensemble_method == 'logistic_regression':
            self.model = LogisticRegression()
            self.model.fit(X_train, y_train)

            # Optimize threshold on validation set
            valid_probas = self.model.predict_proba(X_train)[:, 1]
            thresholds = np.linspace(0, 1, 101)
            best_f1 = 0
            for threshold in thresholds:
                preds = (valid_probas >= threshold).astype(int)
                f1 = f1_score(y_train, preds)
                if f1 > best_f1:
                    best_f1 = f1
                    self.best_threshold = threshold

            logger.info(f"Optimized threshold for logistic regression: {self.best_threshold:.2f}")
            logger.info(f"Best F1 Score on validation set: {best_f1:.4f}")
        elif self.ensemble_method == 'weighted_sum':
            self.train_weighted_sum(X_train, y_train)
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

        # Save the trained model
        self.save_model()

    def evaluate(self):
        # Evaluate on test set
        X_test = np.array(self.test_dataset._features)
        y_test = np.array(self.test_dataset._labels)

        if self.ensemble_method == 'logistic_regression':
            test_probas = self.model.predict_proba(X_test)[:, 1]
        elif self.ensemble_method == 'weighted_sum':
            w1, w2 = self.best_weights
            test_probas = w1 * X_test[:, 0] + w2 * X_test[:, 1]
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")

        test_preds = (test_probas >= self.best_threshold).astype(int)

        # Compute metrics
        accuracy = accuracy_score(y_test, test_preds)
        precision = precision_score(y_test, test_preds)
        recall = recall_score(y_test, test_preds)
        f1 = f1_score(y_test, test_preds)
        roc_auc = roc_auc_score(y_test, test_probas)
        cm = confusion_matrix(y_test, test_preds)

        logger.info(f"Test Accuracy: {accuracy:.4f}")
        logger.info(f"Test Precision: {precision:.4f}")
        logger.info(f"Test Recall: {recall:.4f}")
        logger.info(f"Test F1 Score: {f1:.4f}")
        logger.info(f"Test ROC AUC: {roc_auc:.4f}")

        # Save metrics
        self.save_metrics({
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist(),
        })

        # Generate plots
        self.generate_plots(y_test, test_probas, test_preds)

    def save_metrics(self, metrics):
        metrics_path = os.path.join(self.output_dir, 'test_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Metrics saved to {metrics_path}")

    def save_model(self):
        model_path = os.path.join(self.output_dir, 'ensemble_model.pkl')
        if self.ensemble_method == 'logistic_regression':
            joblib.dump({
                'model': self.model,
                'threshold': self.best_threshold
            }, model_path)
        elif self.ensemble_method == 'weighted_sum':
            # Convert weights to list for JSON serialization
            best_weights_list = list(self.best_weights)
            with open(model_path, 'w') as f:
                json.dump({
                    'weights': best_weights_list,
                    'threshold': self.best_threshold
                }, f)
        logger.info(f"Ensemble model saved to {model_path}")

    def load_model(self):
        model_path = os.path.join(self.output_dir, 'ensemble_model.pkl')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        if self.ensemble_method == 'logistic_regression':
            model_info = joblib.load(model_path)
            self.model = model_info['model']
            self.best_threshold = model_info.get('threshold', 0.5)
        elif self.ensemble_method == 'weighted_sum':
            with open(model_path, 'r') as f:
                params = json.load(f)
            # Convert weights back to tuple
            self.best_weights = tuple(params['weights'])
            self.best_threshold = params.get('threshold', 0.5)
        logger.info(f"Ensemble model loaded from {model_path}")

    def train_weighted_sum(self, X_train, y_train):
        # Optimize weights and threshold
        weights = np.linspace(0, 1, 101)
        thresholds = np.linspace(0, 1, 101)
        best_f1 = 0
        best_score = 0

        # for w1 in weights:
        #     w2 = 1 - w1
        #     combined_probas = w1 * X_train[:, 0] + w2 * X_train[:, 1]
        #     for threshold in thresholds:
        #         preds = (combined_probas >= threshold).astype(int)
        #         f1 = f1_score(y_train, preds)
        #         if f1 > best_f1:
        #             best_f1 = f1
        #             self.best_weights = (w1, w2)
        #             self.best_threshold = threshold

        for w1 in weights:
            w2 = 1 - w1
            combined_probas = w1 * X_train[:, 0] + w2 * X_train[:, 1]
            for threshold in thresholds:
                preds = (combined_probas >= threshold).astype(int)
                score = f1_score(y_train, preds) + recall_score(y_train, preds) + precision_score(y_train, preds) + accuracy_score(y_train, preds)
                if score > best_score:
                    best_score = score
                    self.best_weights = (w1, w2)
                    self.best_threshold = threshold

        logger.info(f"Best weights: w1={self.best_weights[0]:.2f}, w2={self.best_weights[1]:.2f}")
        logger.info(f"Best threshold: {self.best_threshold:.2f}")
        logger.info(f"Best Score on validation set: {best_score:.4f}")

    def generate_plots(self, y_true, y_probas, y_preds):
        plots_dir = os.path.join(self.output_dir, 'plots')
        os.makedirs(plots_dir, exist_ok=True)

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_probas)
        roc_auc = roc_auc_score(y_true, y_probas)

        plt.figure(figsize=(10, 6))
        sns.lineplot(x=fpr, y=tpr, label=f'AUC = {roc_auc:.2f}', color='darkorange')
        plt.plot([0, 1], [0, 1], color='navy', linestyle='--')  # Diagonal line
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')
        plt.savefig(os.path.join(self.output_dir, 'plots', 'roc_auc_curve.png'))
        plt.close()

        # Precision-Recall Curve
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_probas)
        average_precision = average_precision_score(y_true, y_probas)

        # Plot the precision-recall curve using Seaborn
        plt.figure(figsize=(10, 6))
        sns.lineplot(x=recall_vals, y=precision_vals, label=f'AP = {average_precision:.2f}', color='b')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve on Test Data')
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, 'plots', 'precision_recall_curve.png'))
        plt.close()

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix')
        plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'))
        plt.close()

        logger.info("Plots generated and saved.")