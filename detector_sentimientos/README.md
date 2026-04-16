# Clasificador de Sentimientos con Fine-Tuning
Proyecto sencillo, para aprender sobre fine-tuning, donde se entrena usando LoRA el modelo DistilBERT para clasificar sentimientos como positivo o negativo.

## Stack
- `transformers` — modelo base y entrenamiento
- `peft` — fine-tuning eficiente con LoRA
- `datasets` — dataset SST-2
- Google Colab (GPU T4) para entrenamiento

## Estructura
mi_proyecto/
├── config.py           # parámetros del entrenamiento
├── train.py            # pipeline de entrenamiento (se ejecuta en Colab)
├── inferencia.py       # prueba local del modelo
└── modelo_sentimientos/ # carpeta con el modelo descargado

## Entrenamiento
1. Subir `config.py` y `train.py` a Google Drive
2. Abrir Colab, activar GPU T4 y montar Drive
3. Instalar dependencias: `!pip install transformers datasets evaluate peft`
4. Ejecutar: `!python train.py`
5. Guardar y verificar el modelo fusionado antes de descargar

## Inferencia local
1. Descargar la carpeta `modelo_sentimientos` desde Drive
2. Instalar dependencias: `pip install transformers peft torch`
3. Ejecutar: `python inferencia.py`

## Resultados
- Dataset: SST-2
- Modelo base: distilbert-base-uncased
- Parámetros entrenados: ~1% (LoRA)
- Accuracy en validación: ~92%