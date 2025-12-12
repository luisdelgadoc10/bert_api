import torch
from transformers import BertTokenizer, BertForSequenceClassification
from typing import List

MODEL_PATH = "./modelos/bert_extorsion"

# Cargar modelo y tokenizer
def cargar_modelo():
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

# Función para predecir texto largo usando palabras clave del backend
def predecir_texto(texto: str, tokenizer, model, palabras_extorsivas: List[str]):
    # Detectar palabras exactas
    palabras_detectadas = [p for p in palabras_extorsivas if p.lower() in texto.lower()]

    # Predicción BERT
    inputs = tokenizer([texto], truncation=True, padding=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()

    # Resultado: True si BERT predice 1 o hay palabras clave
    es_extorsion = (pred == 1) or (len(palabras_detectadas) > 0)
    return es_extorsion, palabras_detectadas
