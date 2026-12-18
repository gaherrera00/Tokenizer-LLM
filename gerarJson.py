import re
import json
import unicodedata
from collections import Counter
import streamlit as st
# NÃO importe `datasets` aqui no topo: o import é pesado e deixaria a tela vazia.


def CarregarDataSet():
    from datasets import load_dataset  # import tardio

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
            total = splits["train"].num_examples
            if total:
                return total
    except Exception:
        pass
    return None


def ProcessarDados():
    BATCH_SIZE = 1000

    # Aviso e barra aparecem ANTES de conectar ao Hugging Face
    aviso = st.info(
        "⏳ Primeira execução: baixando e processando o dataset. "
        "Pode levar alguns minutos. Aguarde, a página carrega sozinha ao final."
    )
    barra = st.progress(0, text="Conectando ao Hugging Face...")

    word_counts = Counter()

    with st.spinner("Carregando biblioteca e conectando ao Hugging Face..."):
        dataset = CarregarDataSet()
        total = ObterTotalExemplos(dataset)
        lotes = iter(dataset.iter(batch_size=BATCH_SIZE))
        try:
            primeiro = next(lotes)  # o download do 1º lote acontece aqui
        except StopIteration:
            return word_counts, barra, aviso

    def todos_os_lotes():
        yield primeiro
        yield from lotes

    processados = 0

    for batch in todos_os_lotes():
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
                text=f"Processando... {processados:,} de {total:,} textos ({pct}%)",
            )
        else:
            # total desconhecido (streaming): barra assintótica + contador de textos
            pct = min(95, int(95 * processados / (processados + 50_000)))
            barra.progress(
                pct,
                text=f"Processando... {processados:,} textos lidos",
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
