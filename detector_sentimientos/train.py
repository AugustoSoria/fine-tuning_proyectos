import numpy as np
import evaluate

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    pipeline
)
from peft import get_peft_model, LoraConfig, TaskType

import config

# ─── 1. Cargar dataset ────────────────────────────────
print("Cargando dataset...")
dataset = load_dataset(config.DATASET_NAME)

# ─── 2. Tokenizar ─────────────────────────────────────
print("Tokenizando...")
tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

def tokenize(examples):
    return tokenizer(
        examples[config.TEXT_COLUMN],
        truncation=config.TRUNCATION,
        padding=config.PADDING,
        max_length=config.MAX_LENGTH
    )

tokenized_dataset = dataset.map(tokenize, batched=True)

# ─── 3. Cargar modelo base ────────────────────────────
print("Cargando modelo...")
model = AutoModelForSequenceClassification.from_pretrained(
    config.MODEL_NAME,
    num_labels=config.NUM_LABELS,
    id2label=config.ID2LABEL,
    label2id=config.LABEL2ID
)

# ─── 4. Aplicar LoRA ──────────────────────────────────
print("Aplicando LoRA...")
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=config.LORA_R,
    lora_alpha=config.LORA_ALPHA,
    lora_dropout=config.LORA_DROPOUT,
    target_modules=config.LORA_TARGET_MODULES
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ─── 5. Métricas ──────────────────────────────────────
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

# ─── 6. Entrenar ──────────────────────────────────────
print("Entrenando...")
training_args = TrainingArguments(
    output_dir=config.OUTPUT_DIR,
    num_train_epochs=config.NUM_EPOCHS,
    per_device_train_batch_size=config.TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
    learning_rate=config.LEARNING_RATE,
    eval_strategy=config.EVAL_STRATEGY,
    save_strategy=config.SAVE_STRATEGY,
    load_best_model_at_end=config.LOAD_BEST_MODEL
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    compute_metrics=compute_metrics,
    data_collator=data_collator
)

trainer.train()

# ─── 7. Probar el modelo ──────────────────────────────
print("\nProbando el modelo con frases nuevas:")
classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)

for frase in config.TEST_SENTENCES:
    resultado = classifier(frase)
    print(f"  {frase}\n  → {resultado}\n")