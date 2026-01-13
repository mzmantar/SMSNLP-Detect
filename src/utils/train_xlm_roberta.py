# train_pipeline_zenml.py
import os
import gc
import logging
from collections import Counter
from typing import Tuple

import torch
import numpy as np
import optuna
import mlflow
import mlflow.pytorch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
    TrainerCallback,
    EarlyStoppingCallback,
)
from zenml.steps import step, Output
from zenml.pipelines import pipeline

# =======================
# Ajouter le projet au path
# =======================
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.dataset_loader import DatasetLoader

# =======================
# Tokenization
# =======================
def tokenize(tokenizer, examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False,
        max_length=128,
    )

# =======================
# Metrics
# =======================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    accuracy = (preds == labels).mean()
    tp = ((preds == 1) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {"accuracy": float(accuracy), "f1": float(f1)}

# =======================
# Callback MLflow
# =======================
class MLflowCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            for k, v in logs.items():
                mlflow.log_metric(k, v, step=state.global_step)
            if "loss" in logs:
                msg = f"[Step {state.global_step}] loss={logs['loss']:.4f}"
                if "eval_f1" in logs:
                    msg += f" eval_f1={logs['eval_f1']:.4f}"
                logging.info(msg)

# =======================
# Custom Trainer
# =======================
class CustomTrainer(Trainer):
    def __init__(self, class_weights=None, device="cpu", **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights.to(device) if class_weights is not None else None
        self.device = device

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").to(self.device)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss

# =======================
# Steps ZenML
# =======================

@step
def load_data_step(data_path: str) -> Output(train_raw=Dataset, eval_raw=Dataset):
    loader = DatasetLoader(data_path)
    df = loader.load_csv()
    try:
        X_train, X_test, y_train, y_test = loader.train_test_split(test_size=0.1)
        train_raw = Dataset.from_dict({"text": X_train, "label": list(y_train)})
        eval_raw = Dataset.from_dict({"text": X_test, "label": list(y_test)})
    except Exception:
        ds = Dataset.from_dict({"text": df["text"], "label": list(df["label"])}).train_test_split(test_size=0.1)
        train_raw, eval_raw = ds["train"], ds["test"]
    return train_raw, eval_raw

@step
def prepare_tokenizer_step(model_name: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer

@step
def prepare_datasets_step(tokenizer: AutoTokenizer, train_raw: Dataset, eval_raw: Dataset) -> Output(train_ds=Dataset, eval_ds=Dataset):
    train_ds = train_raw.map(lambda x: tokenize(tokenizer, x), batched=True)
    eval_ds = eval_raw.map(lambda x: tokenize(tokenizer, x), batched=True)
    return train_ds, eval_ds

@step
def compute_class_weights_step(train_ds: Dataset) -> torch.Tensor:
    labels = train_ds["label"]
    counts = Counter(labels)
    weights = torch.tensor([1.0 / counts[i] for i in range(len(counts))], dtype=torch.float)
    weights = weights / weights.sum() * len(counts)
    return weights

@step
def train_model_step(
    train_ds: Dataset,
    eval_ds: Dataset,
    class_weights: torch.Tensor,
    tokenizer: AutoTokenizer,
    model_name: str,
    output_dir: str,
    trials: int = 2,
    seed: int = 42
) -> str:
    import inspect
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    mlflow.set_experiment("spam_sms_xlm_roberta")
    best_model_dir = os.path.join(output_dir, "best_model")
    os.makedirs(best_model_dir, exist_ok=True)

    def objective(trial):
        lr = trial.suggest_float("lr", 5e-6, 5e-5, log=True)
        batch_size = trial.suggest_categorical("batch_size", [4, 8, 16])
        epochs = trial.suggest_int("epochs", 2, 5)
        weight_decay = trial.suggest_float("weight_decay", 0.0, 0.3)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

        training_args = TrainingArguments(
            output_dir=os.path.join(output_dir, "trial"),
            learning_rate=lr,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            weight_decay=weight_decay,
            evaluation_strategy="steps",
            save_strategy="steps",
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=0 if os.name=="nt" else 2,
            report_to="none",
            seed=seed,
        )

        trainer = CustomTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            compute_metrics=compute_metrics,
            data_collator=DataCollatorWithPadding(tokenizer),
            callbacks=[MLflowCallback(), EarlyStoppingCallback(early_stopping_patience=2)],
            class_weights=class_weights,
            device=device,
        )

        with mlflow.start_run(nested=True):
            mlflow.log_params({"lr": lr, "batch_size": batch_size, "epochs": epochs, "weight_decay": weight_decay})
            trainer.train()
            metrics = trainer.evaluate()
            mlflow.log_metrics(metrics)
            f1 = metrics["eval_f1"]

            # Sauvegarde du meilleur modèle
            try:
                trainer.save_model(best_model_dir)
                tokenizer.save_pretrained(best_model_dir)
                mlflow.pytorch.log_model(model, name="best_model")
            except Exception:
                mlflow.log_artifacts(best_model_dir, artifact_path="best_model")

        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        return f1

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=trials)
    logging.info(f"BEST F1 = {study.best_value:.4f}")
    logging.info(f"BEST PARAMS = {study.best_params}")

    return best_model_dir

# =======================
# Pipeline ZenML
# =======================
@pipeline
def spam_training_pipeline(data_path: str, model_name: str, output_dir: str, trials: int = 2):
    train_raw, eval_raw = load_data_step(data_path=data_path)
    tokenizer = prepare_tokenizer_step(model_name=model_name)
    train_ds, eval_ds = prepare_datasets_step(tokenizer=tokenizer, train_raw=train_raw, eval_raw=eval_raw)
    class_weights = compute_class_weights_step(train_ds=train_ds)
    best_model_dir = train_model_step(
        train_ds=train_ds,
        eval_ds=eval_ds,
        class_weights=class_weights,
        tokenizer=tokenizer,
        model_name=model_name,
        output_dir=output_dir,
        trials=trials
    )

    return best_model_dir

# =======================
# Run pipeline
# =======================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pipeline_instance = spam_training_pipeline(
        data_path="data/Spam SMS Collection",
        model_name="xlm-roberta-base",
        output_dir="models/xlm_roberta",
        trials=2
    )
    pipeline_instance.run()
