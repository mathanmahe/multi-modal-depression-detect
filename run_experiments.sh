#!/bin/bash

name="Jonathan Meystrik"
gtid="903944074"
seed=42
data_dir="./data"
oversample=True

# Determine whether to include the --oversampling flag
if [ "$oversample" = "True" ]; then
  oversample_flag="--oversampling"
else
  oversample_flag=""
fi

# List of models to experiment with
models=(
    "bert-base-uncased"
    "bert-large-uncased"
    "distilbert-base-uncased"
    "allenai/longformer-base-4096"
)

num_epochs=(
    3
    6
)

# Loop over each model
for model_name in "${models[@]}"; do
    for n_epochs in "${num_epochs[@]}"; do
        echo "Running experiment with model: $model_name for $n_epochs epochs"

        # Set default hyperparameters
        lr=0.00005
        batch_size=8
        max_length=512
        warmup_ratio=0.1
        weight_decay=0.01  # Added weight decay

        # Adjust hyperparameters for specific models if necessary
        if [ "$model_name" == "bert-base-uncased" ]; then
            lr=0.00003  # Reduced learning rate
        elif [ "$model_name" == "bert-large-uncased" ]; then
            lr=0.00001  # Reduced learning rate
            batch_size=8
        elif [ "$model_name" == "distilbert-base-uncased" ]; then
            lr=0.00003  # Reduced learning rate
            
        elif [[ "$model_name" == *"allenai/longformer-base-4096"* ]]; then
            lr=0.00002  # Reduced learning rate
            max_length=1024
            batch_size=8
        fi

        # Run the experiment
        CUDA_VISIBLE_DEVICES=$1 python run.py \
        --name "$name" \
        --gtid "$gtid" \
        --data_dir $data_dir \
        --bert_model_name_or_path "$model_name" \
        --max_length $max_length \
        --lr $lr \
        --batch_size $batch_size \
        --n_epochs $n_epochs \
        --warmup_ratio $warmup_ratio \
        --weight_decay $weight_decay \
        --seed $seed \
        $oversample_flag
    done
done