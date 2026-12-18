from gerarJson import *
import streamlit as st
import json
from pathlib import Path

st.set_page_config(page_title="Tokenizer", layout="wide")
st.title("Tokenizer")

arquivo = Path("vocab.json")

if not arquivo.is_file():
    st.info(
        "⏳ Na primeira execução o dataset do Hugging Face será baixado e "
        "processado. Isso pode levar alguns minutos. Acompanhe a barra abaixo."
    )

    # ---- UI de progresso ----
    progress_bar = st.progress(0.0)
    status = st.empty()

    def atualizar(pct, msg):
        progress_bar.progress(min(max(pct, 0.0), 1.0))
        status.text(msg)

    try:
        # 1) Processar dataset (0.0 -> 0.95)
        word_counts = ProcessarDados(progress_callback=atualizar)

        # 2) Gerar JSON (reaproveita a mesma barra, 0.95 -> 1.0)
        def atualizar_json(pct, msg):
            # mapeia 0..1 -> 0.95..1.0
            atualizar(0.95 + 0.05 * pct, msg)

        GerarJson(word_counts, caminho=str(arquivo), progress_callback=atualizar_json)

        progress_bar.empty()
        status.empty()
        st.success("✅ Vocabulário gerado com sucesso!")
    except Exception as e:
        progress_bar.empty()
        status.empty()
        st.error(f"❌ Erro ao processar: {e}")
        st.stop()
else:
    st.info("📦 Vocabulário já existe, carregando...")

with open(arquivo, "r", encoding="utf-8") as f:
    vocab = json.load(f)

st.caption(f"Total de tokens no vocabulário: {len(vocab)}")

# o JS só precisa de {token: id}
ids = {token: info["id"] for token, info in vocab.items()}
ids_json = json.dumps(ids, ensure_ascii=False).replace("</", "<\\/")

HTML = """
<style>
  * { box-sizing: border-box; }
</style>
"""
# ... resto do seu HTML/JS original continua aqui ...
