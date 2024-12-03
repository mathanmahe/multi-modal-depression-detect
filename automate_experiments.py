import os
import json
import subprocess
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

# Define paths and configurations
name = "Jonathan Meystrik"
gtid = "903944074"
ensemble_method = "weighted_sum"
seed = 42

baseline_data_dir = "../baseline-edaic-modality-ablation"
llm_data_dir = "../transcript_classifier/outputs"

# Define the models with their files and modalities
baselines = {
    'baseline_A': {
        'valid_file': "temporal-evaluator:baseline-edaic-modality-ablation:audio-run-1:over-time:validation.json",
        'test_file': "temporal-evaluator:baseline-edaic-modality-ablation:audio-run-1:over-time:test.json",
        'metrics_file': "temporal-evaluator:baseline-edaic-modality-ablation:audio-run-1:test.csv",
        'modality': 'A'
    },
    'baseline_AV': {
        'valid_file': "temporal-evaluator:baseline-edaic-modality-ablation:audiovisual-run-1:over-time:validation.json",
        'test_file': "temporal-evaluator:baseline-edaic-modality-ablation:audiovisual-run-1:over-time:test.json",
        'metrics_file': "temporal-evaluator:baseline-edaic-modality-ablation:audiovisual-run-1:test.csv",
        'modality': 'AV'
    },
    'baseline_V': {
        'valid_file': "temporal-evaluator:baseline-edaic-modality-ablation:video-run-1:over-time:validation.json",
        'test_file': "temporal-evaluator:baseline-edaic-modality-ablation:video-run-1:over-time:test.json",
        'metrics_file': "temporal-evaluator:baseline-edaic-modality-ablation:video-run-1:test.csv",
        'modality': 'V'
    }
}

perceivers = {
    'perceiver_A': {
        'valid_file': "temporal-evaluator:perceiver-edaic-modality-ablation:audio-run-1:over-time:validation.json",
        'test_file': "temporal-evaluator:perceiver-edaic-modality-ablation:audio-run-1:over-time:test.json",
        'metrics_file': "temporal-evaluator:perceiver-edaic-modality-ablation:audio-run-1:test.csv",
        'modality': 'A'
    },
    'perceiver_AV': {
        'valid_file': "temporal-evaluator:perceiver-edaic-modality-ablation:audiovisual-run-1:over-time:validation.json",
        'test_file': "temporal-evaluator:perceiver-edaic-modality-ablation:audiovisual-run-1:over-time:test.json",
        'metrics_file': "temporal-evaluator:perceiver-edaic-modality-ablation:audiovisual-run-1:test.csv",
        'modality': 'AV'
    },
    'perceiver_V': {
        'valid_file': "temporal-evaluator:perceiver-edaic-modality-ablation:video-run-1:over-time:validation.json",
        'test_file': "temporal-evaluator:perceiver-edaic-modality-ablation:video-run-1:over-time:test.json",
        'metrics_file': "temporal-evaluator:perceiver-edaic-modality-ablation:video-run-1:test.csv",
        'modality': 'V'
    }
}

llms = {
    'longformer_3': {
        'valid_file': "model_allenai_longformer-base-4096_epochs_3_ml_1024_lr_2e-05_bs_8_oversampling/llm-evaluator:allenai_longformer-base-4096:transcripts:valid.json",
        'test_file': "model_allenai_longformer-base-4096_epochs_3_ml_1024_lr_2e-05_bs_8_oversampling/llm-evaluator:allenai_longformer-base-4096:transcripts:test.json",
        'metrics_file': "model_allenai_longformer-base-4096_epochs_3_ml_1024_lr_2e-05_bs_8_oversampling/test_metrics.csv",
        'modality': 'T'
    },
    'longformer_6': {
        'valid_file': "model_allenai_longformer-base-4096_epochs_6_ml_1024_lr_2e-05_bs_8_oversampling/llm-evaluator:allenai_longformer-base-4096:transcripts:valid.json",
        'test_file': "model_allenai_longformer-base-4096_epochs_6_ml_1024_lr_2e-05_bs_8_oversampling/llm-evaluator:allenai_longformer-base-4096:transcripts:test.json",
        'metrics_file': "model_allenai_longformer-base-4096_epochs_6_ml_1024_lr_2e-05_bs_8_oversampling/test_metrics.csv",
        'modality': 'T'
    },
    'bert_base_3': {
        'valid_file': "model_bert-base-uncased_epochs_3_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:bert-base-uncased:transcripts:valid.json",
        'test_file': "model_bert-base-uncased_epochs_3_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:bert-base-uncased:transcripts:test.json",
        'metrics_file': "model_bert-base-uncased_epochs_3_ml_512_lr_3e-05_bs_8_oversampling/test_metrics.csv",
        'modality': 'T'
    },
    'bert_base_6': {
        'valid_file': "model_bert-base-uncased_epochs_6_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:bert-base-uncased:transcripts:valid.json",
        'test_file': "model_bert-base-uncased_epochs_6_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:bert-base-uncased:transcripts:test.json",
        'metrics_file': "model_bert-base-uncased_epochs_6_ml_512_lr_3e-05_bs_8_oversampling/test_metrics.csv",
        'modality': 'T'
    },
    'bert_large_6': {
        'valid_file': "model_bert-large-uncased_epochs_6_ml_512_lr_1e-05_bs_8_oversampling/llm-evaluator:bert-large-uncased:transcripts:valid.json",
        'test_file': "model_bert-large-uncased_epochs_6_ml_512_lr_1e-05_bs_8_oversampling/llm-evaluator:bert-large-uncased:transcripts:test.json",
        'metrics_file': "model_bert-large-uncased_epochs_6_ml_512_lr_1e-05_bs_8_oversampling/test_metrics.csv",
        'modality': 'T'
    },
    'distilbert_3':{
        'valid_file':"model_distilbert-base-uncased_epochs_3_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:distilbert-base-uncased:transcripts:valid.json",
        'test_file':"model_distilbert-base-uncased_epochs_3_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:distilbert-base-uncased:transcripts:test.json",
        'metrics_file':"model_distilbert-base-uncased_epochs_3_ml_512_lr_3e-05_bs_8_oversampling/test_metrics.csv",
        'modality':'T'
    },
    'distilbert_6':{
        'valid_file':"model_distilbert-base-uncased_epochs_6_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:distilbert-base-uncased:transcripts:valid.json",
        'test_file':"model_distilbert-base-uncased_epochs_6_ml_512_lr_3e-05_bs_8_oversampling/llm-evaluator:distilbert-base-uncased:transcripts:test.json",
        'metrics_file':"model_distilbert-base-uncased_epochs_6_ml_512_lr_3e-05_bs_8_oversampling/test_metrics.csv",
        'modality':'T'
    }
}

# Function to extract metrics from baseline/perceiver CSV files
def get_baseline_metrics(metrics_csv_path, model_name, modality):
    df = pd.read_csv(os.path.join(baseline_data_dir, metrics_csv_path))
    f1 = df.loc[0, 'f1']
    precision = df.loc[0, 'precision']
    recall = df.loc[0, 'recall']
    return {
        'name': model_name,
        'modality': modality,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# Function to extract metrics from LLM CSV files
def get_llm_metrics(metrics_csv_path, model_name, modality):
    df = pd.read_csv(os.path.join(llm_data_dir, metrics_csv_path))
    f1 = df.loc[0, 'macro_avg_f1']
    precision = df.loc[0, 'macro_avg_precision']
    recall = df.loc[0, 'macro_avg_recall']
    return {
        'name': model_name,
        'modality': modality,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# Function to run ensemble experiments
def run_weighted_sum_experiment(baseline_files, llm_files, output_dir):
    baseline_valid_file, baseline_test_file = baseline_files
    llm_valid_file, llm_test_file = llm_files

    # Build the command to run the experiment
    cmd = [
        'python', 'run.py',
        '--name', name,
        '--gtid', gtid,
        '--ensemble_method', ensemble_method,
        '--baseline_data_dir', baseline_data_dir,
        '--llm_data_dir', llm_data_dir,
        '--baseline_valid_file', baseline_valid_file,
        '--baseline_test_file', baseline_test_file,
        '--llm_valid_file', llm_valid_file,
        '--llm_test_file', llm_test_file,
        '--output_dir', output_dir,
        '--seed', str(seed),
        '--do_train', 'True'
    ]
    # Run the command
    print(f"Running ensemble experiment: {baseline_valid_file} + {llm_valid_file}")
    subprocess.run(cmd, check=True)

    # Read the metrics from the test_metrics.json file
    metrics_path = os.path.join(output_dir, 'test_metrics.json')
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    return {
        'f1': metrics['f1_score'],
        'precision': metrics['precision'],
        'recall': metrics['recall']
    }

# Collect metrics
metrics_list = []

# Collect metrics for baselines
for model_name, model_info in baselines.items():
    metrics = get_baseline_metrics(model_info['metrics_file'], model_name, model_info['modality'])
    metrics_list.append(metrics)

# Collect metrics for perceivers
for model_name, model_info in perceivers.items():
    metrics = get_baseline_metrics(model_info['metrics_file'], model_name, model_info['modality'])
    metrics_list.append(metrics)

# Collect metrics for LLMs
for model_name, model_info in llms.items():
    metrics = get_llm_metrics(model_info['metrics_file'], model_name, model_info['modality'])
    metrics_list.append(metrics)

# Run ensemble experiments and collect metrics
for baseline_name, baseline_info in {**baselines, **perceivers}.items():
    for llm_name, llm_info in llms.items():
        # Define output directory for the experiment
        output_dir = f"./outputs/{baseline_name}_{llm_name}"
        os.makedirs(output_dir, exist_ok=True)
        # Run the experiment
        try:
            ensemble_metrics = run_weighted_sum_experiment(
                baseline_files=(baseline_info['valid_file'], baseline_info['test_file']),
                llm_files=(llm_info['valid_file'], llm_info['test_file']),
                output_dir=output_dir
            )
            # Add the metrics to the list
            metrics_list.append({
                'name': f"{baseline_name} + {llm_name}",
                'modality': baseline_info['modality'] + '+T',
                'f1': ensemble_metrics['f1'],
                'precision': ensemble_metrics['precision'],
                'recall': ensemble_metrics['recall']
            })
        except Exception as e:
            print(f"Failed to run ensemble for {baseline_name} and {llm_name}: {e}")

# Convert the list to a DataFrame and save to CSV
df_metrics = pd.DataFrame(metrics_list)
df_metrics.to_csv('all_models_metrics.csv', index=False)
print("Metrics saved to all_models_metrics.csv")