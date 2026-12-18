import re
import json
import unicodedata
from collections import Counter
from datasets import load_dataset
import streamlit as st


def CarregarDataSet():
    token = st.secrets.get("HF_TOKEN")

    return load_dataset(
        "celsowm/srp-gpt2-ptbr-corpus",
        split="train",
        streaming=True,
        token=token,
    )


def ObterTotalExemplos(dataset):
    """Tenta descobrir quantos textos o dataset tem. Retorna None se não souber."""
    try:
        splits = dataset.info.splits
        if splits and "train" in splits:
            return splits["train"].num_examples
    except Exception:
        pass
    return None


def ProcessarDados():
    BATCH_SIZE = 1000

    # A barra e o aviso aparecem ANTES de conectar ao Hugging Face
    aviso = st.info(
        "⏳ Primeira execução: estamos baixando e processando o dataset. "
        "Isso pode levar alguns minutos. Aguarde, a página carrega sozinha ao final."
    )
    barra = st.progress(0, text="Conectando ao Hugging Face...")

    dataset = CarregarDataSet()
    total = ObterTotalExemplos(dataset)

    word_counts = Counter()
    processados = 0

    for i, batch in enumerate(dataset.iter(batch_size=BATCH_SIZE)):
        textos = batch["text"]

        for texto in textos:
            if not texto:
                continue

            texto = unicodedata.normalize("NFC", texto.lower())
            tokens = re.findall(r"\w+|[^\w\s]", texto)

            word_counts.update(tokens)

            # caracteres individuais para fallback
            for token in tokens:
                if token.isalnum() or "_" in token:
                    word_counts.update(token)

        processados += len(textos)

        if total:
            # total conhecido: porcentagem real
            pct = min(99, int(processados / total * 100))
            barra.progress(
                pct,
                text=f"Processando dataset... {processados:,} de {total:,} textos ({pct}%)",
            )
        else:
            # total desconhecido (streaming): a barra avança de forma
            # assintótica e o texto mostra quantos textos já foram lidos
            pct = min(95, int(95 * processados / (processados + 50_000)))
            barra.progress(
                pct,
                text=f"Processando dataset... {processados:,} textos lidos",
            )

    barra.progress(100, text="Dataset processado! Gerando vocabulário...")
    return word_counts, barra, aviso


def GerarJson(word_counts):
    vocabulary = {}

    for token_id, (palavra, frequencia) in enumerate(
        word_counts.most_common(), start=1
    ):
        vocabulary[palavra] = {"id": token_id, "frequency": frequencia}

    with open("vocab.json", "w", encoding="utf-8") as arquivo:
        json.dump(vocabulary, arquivo, ensure_ascii=False, indent=2)

    print("Vocabulário salvo!")
