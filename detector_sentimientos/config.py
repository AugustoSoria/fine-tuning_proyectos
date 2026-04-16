# ─── Modelo ───────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"

# ─── Dataset ──────────────────────────────────────────
DATASET_NAME = "sst2"
TEXT_COLUMN = "sentence"    # nombre de la columna con el texto
LABEL_COLUMN = "label"      # nombre de la columna con la etiqueta

# ─── Clases ───────────────────────────────────────────
NUM_LABELS = 2
ID2LABEL = {0: "negativo", 1: "positivo"}
LABEL2ID = {"negativo": 0, "positivo": 1}

# ─── Tokenización ─────────────────────────────────────
MAX_LENGTH = 128        # largo máximo de cada texto
PADDING = False
TRUNCATION = True

# ─── LoRA ─────────────────────────────────────────────
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["q_lin", "v_lin"]

# ─── Entrenamiento ────────────────────────────────────
OUTPUT_DIR = "./resultados"
NUM_EPOCHS = 3
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
LEARNING_RATE = 2e-4
EVAL_STRATEGY = "epoch"
SAVE_STRATEGY = "epoch"
LOAD_BEST_MODEL = True

# ─── Inferencia (prueba final) ────────────────────────
TEST_SENTENCES = [
    "This movie was absolutely wonderful!",
    "I hated every single minute of it.",
    "It was okay, nothing special."
]