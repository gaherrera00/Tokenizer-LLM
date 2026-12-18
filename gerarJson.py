import json
import re
from pathlib import Path

from datasets import load_dataset


def tokenizar(texto: str):
    """
    Tokenização simples: separa palavras e pontuação.
    Troque por sua lógica (nltk, regex custom, etc.) se necessário.
    """
    if not texto:
        return []
    # palavras (letras/números) OU pontuação isolada
    return re.findall(r"\w+|[^\w\s]", texto.lower())


def ProcessarDados(progress_callback=None):
    """
    Baixa o dataset do Hugging Face e conta a frequência de tokens.

    progress_callback: função opcional (pct: float 0..1, msg: str)
    """
    def report(pct, msg):
        if progress_callback:
            progress_callback(pct, msg)

    # ---- 1) Download do dataset ----
    report(0.05, "⬇️ Baixando dataset do Hugging Face (primeira vez pode demorar)...")
    dataset = load_dataset("seu/dataset", split="train")  # <-- AJUSTE AQUI

    total = len(dataset)
    report(0.30, f"✅ Dataset carregado ({total} exemplos). Processando...")

    # ---- 2) Contagem de tokens ----
    word_counts = {}
    atualizar_a_cada = max(1, total // 100)  # atualiza ~100 vezes

    for i, exemplo in enumerate(dataset):
        texto = exemplo.get("text", "")
        for token in tokenizar(texto):
            word_counts[token] = word_counts.get(token, 0) + 1

        # atualiza progresso a cada N exemplos
        if i % atualizar_a_cada == 0:
            # 0.30 -> 0.95 conforme avança
            pct = 0.30 + 0.65 * (i / max(1, total))
            report(pct, f"🔤 Processando... {i}/{total} exemplos")

    report(0.95, f"✅ Processamento concluído. {len(word_counts)} tokens únicos.")
    return word_counts


def GerarJson(word_counts, caminho="vocab.json", progress_callback=None):
    """
    Gera vocab.json com ordenação por frequência (mais frequente = id menor).

    progress_callback: função opcional (pct: float 0..1, msg: str)
    """
    def report(pct, msg):
        if progress_callback:
            progress_callback(pct, msg)

    report(0.0, "📊 Ordenando tokens por frequência...")

    # ordena por frequência desc, desempata por token asc
    itens = sorted(word_counts.items(), key=lambda kv: (-kv[1], kv[0]))

    report(0.3, "📝 Montando vocabulário...")

    vocab = {}
    total = len(itens)
    atualizar_a_cada = max(1, total // 50)

    for i, (token, freq) in enumerate(itens):
        vocab[token] = {"id": i, "freq": freq}
        if i % atualizar_a_cada == 0:
            pct = 0.3 + 0.5 * (i / max(1, total))
            report(pct, f"📝 Montando vocabulário... {i}/{total}")

    report(0.85, f"💾 Gravando {caminho}...")
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    report(1.0, "✅ vocab.json gerado com sucesso!")
    return vocab
