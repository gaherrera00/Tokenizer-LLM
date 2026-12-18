import streamlit as st

# O título aparece imediatamente, antes de qualquer import pesado
st.title("Tokenizer")

import json
import streamlit.components.v1 as components
from pathlib import Path
from gerarJson import ProcessarDados, GerarJson

arquivo = Path("vocab.json")

if not arquivo.is_file():
    word_counts, barra, aviso = ProcessarDados()
    GerarJson(word_counts)
    barra.empty()
    aviso.empty()
    st.rerun()  # recarrega a página já com o vocab.json pronto

with open(arquivo, "r", encoding="utf-8") as f:
    vocab = json.load(f)


# o JS só precisa de {token: id}
ids = {token: info["id"] for token, info in vocab.items()}
ids_json = json.dumps(ids, ensure_ascii=False).replace("</", "<\\/")

HTML = """
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Source Sans Pro", sans-serif; }
  .wrap { position: relative; width: 100%; height: 130px; }
  .backdrop, textarea {
    position: absolute; inset: 0;
    width: 100%; height: 100%;
    margin: 0; padding: 12px 14px;
    border: 1px solid #ccc; border-radius: 8px;
    font: 20px/1.6 "Source Sans Pro", sans-serif;
    letter-spacing: normal;
    white-space: pre-wrap; word-wrap: break-word; overflow: auto;
  }
  .backdrop {
    background: #1E1E1E;
    color: transparent;
    pointer-events: none;
    overflow: hidden;
  }
  textarea {
    background: transparent;
    color: #FFFFFF;
    caret-color: #FFFFFF;
    resize: none;
    outline: none;
  }
  textarea:focus {
    border-color: #888888;
  }
  mark { color: transparent; border-radius: 4px; padding: 2px 0; }
  .ids { margin-top: 16px; line-height: 2.4; }
  .ids .label { font-weight: 600; color: #888; margin-bottom: 4px; font-size: 14px; }
  .chip {
    display: inline-block; padding: 2px 8px; margin: 0 4px 0 0;
    border-radius: 4px; font-family: monospace; font-size: 15px; color: #111;
  }
</style>

<div class="wrap">
  <div class="backdrop" id="backdrop"></div>
  <textarea id="input" placeholder="Digite sua mensagem" spellcheck="false"></textarea>
</div>
<div class="ids">
  <div class="label">Token IDs</div>
  <div id="ids"></div>
</div>

<script>
const vocab = __VOCAB__;
let maxLen = 1;
for (const k in vocab) if (k.length > maxLen) maxLen = k.length;

const input = document.getElementById("input");
const backdrop = document.getElementById("backdrop");
const idsBox = document.getElementById("ids");

function cor(id) {
  if (id === null) return "rgba(255, 70, 70, 0.45)";
  const h = (id * 137.508) % 360;
  return `hsla(${h}, 85%, 70%, 0.65)`;
}

function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// retorna [{start, end, id}] com posições no texto original
function encode(text) {
  const lower = text.toLowerCase().length === text.length ? text.toLowerCase() : text;
  const re = /[\\p{L}\\p{N}_]+|[^\\p{L}\\p{N}_\\s]/gu;
  const out = [];

  for (const m of lower.matchAll(re)) {
    const tok = m[0];
    const base = m.index;

    if (tok in vocab) {
      out.push({ start: base, end: base + tok.length, id: vocab[tok] });
      continue;
    }

    let pos = 0;
    while (pos < tok.length) {
      let achou = false;
      for (let t = Math.min(maxLen, tok.length - pos); t > 0; t--) {
        const parte = tok.slice(pos, pos + t);
        if (parte in vocab) {
          out.push({ start: base + pos, end: base + pos + t, id: vocab[parte] });
          pos += t;
          achou = true;
          break;
        }
      }
      if (!achou) {
        out.push({ start: base + pos, end: base + tok.length, id: null });
        break;
      }
    }
  }
  return out;
}

function render() {
  const text = input.value;
  const tokens = encode(text);

  let html = "";
  let chips = "";
  let cursor = 0;

  for (const t of tokens) {
    html += esc(text.slice(cursor, t.start));
    html += `<mark style="background:${cor(t.id)}">${esc(text.slice(t.start, t.end))}</mark>`;
    cursor = t.end;
    chips += `<span class="chip" style="background:${cor(t.id)}">${t.id === null ? "UNK" : t.id}</span>`;
  }
  html += esc(text.slice(cursor));

  backdrop.innerHTML = html + "\\n ";
  backdrop.scrollTop = input.scrollTop;
  idsBox.innerHTML = chips;
}

input.addEventListener("input", render);
input.addEventListener("scroll", () => { backdrop.scrollTop = input.scrollTop; });
render();
</script>
"""

components.html(HTML.replace("__VOCAB__", ids_json), height=330)
