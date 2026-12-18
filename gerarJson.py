
import re
import json
import unicodedata
from collections import Counter
from datasets import load_dataset
import streamlit as st


def CarregarDataSet():
    token = st.secrets.get("HF_TOKEN")

    dataset = load_dataset(
        "celsowm/srp-gpt2-ptbr-corpus",
        split="train",
        streaming=True,
        token=token
    )

    return dataset


def ProcessarDados():

    dataset = CarregarDataSet()

    word_counts = Counter()
    BATCH_SIZE = 1000

    progress_bar = st.progress(0, text="Conectando ao Hugging Face...")

    status = st.empty()

    for i, batch in enumerate(dataset.iter(batch_size=BATCH_SIZE)):

        textos = batch["text"]

        for texto in textos:

            if not texto:
                continue

            texto = unicodedata.normalize("NFC", texto.lower())

            tokens = re.findall(r"\w+|[^\w\s]", texto)

            word_counts.update(tokens)

            for token in tokens:
                if token.isalnum() or "_" in token:
                    word_counts.update(token)

        progress_bar.progress(
            min(99, i % 100 + 1),
            text=f"Importando e processando dataset... Lote {i + 1}"
        )

    progress_bar.progress(100, text="Dataset processado!")

    status.empty()

    return word_counts


def GerarJson(word_counts):

    vocabulary = {}

    for token_id, (palavra, frequencia) in enumerate(
        word_counts.most_common(), start=1
    ):

        vocabulary[palavra] = {
            "id": token_id,
            "frequency": frequencia
        }

    with open("vocab.json", "w", encoding="utf-8") as arquivo:
        json.dump(vocabulary, arquivo, ensure_ascii=False, indent=2)

    print("Vocabulário salvo!")



def ProcessarDados():

    dataset = CarregarDataSet()

    word_counts = Counter()
    BATCH_SIZE = 1000

    progress_bar = st.progress(0, text="Processando dataset...")

    for i, batch in enumerate(dataset.iter(batch_size=BATCH_SIZE)):

        textos = batch["text"]

        for texto in textos:

            if not texto:
                continue

            texto = unicodedata.normalize("NFC", texto.lower())

            tokens = re.findall(r"\w+|[^\w\s]", texto)

            word_counts.update(tokens)

            # Adiciona caracteres individuais para fallback
            for token in tokens:
                if token.isalnum() or "_" in token:
                    word_counts.update(token)

        progress_bar.progress((i % 100) + 1, text=f"Processando lote {i + 1}...")

    progress_bar.empty()

    return word_counts


def GerarJson(word_counts):

    vocabulary = {}

    for token_id, (palavra, frequencia) in enumerate(
        word_counts.most_common(), start=1
    ):

        vocabulary[palavra] = {"id": token_id, "frequency": frequencia}

    with open("vocab.json", "w", encoding="utf-8") as arquivo:

        json.dump(vocabulary, arquivo, ensure_ascii=False, indent=2)

    print("Vocabulário salvo!")
