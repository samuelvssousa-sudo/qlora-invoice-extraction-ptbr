import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ["Carlito-Regular.ttf", "Carlito-Bold.ttf"]: fm.fontManager.addfont("/usr/share/fonts/truetype/crosextra/" + f)
plt.rcParams.update({"font.family": "Carlito", "font.size": 10, "axes.edgecolor": "#d8dcd4", "xtick.color": "#4a524a", "ytick.color": "#8a8f86"})
INK, MUTED, LIME = "#101810", "#b4b9b0", "#b0e607"
M = json.load(open("../../results/metricas.json"))
B, F = M["base"], M["finetuned"]
br = lambda x: f"{x:.0f}%" if x == int(x) else f"{x:.1f}%".replace(".", ",")

def barras(ax, rotulos, vb, vf, titulo):
    import numpy as np
    x = np.arange(len(rotulos)); w = 0.36
    ax.bar(x - w/2 - 0.01, vb, w, color=MUTED, label="Modelo base", zorder=3)
    ax.bar(x + w/2 + 0.01, vf, w, color=INK, label="Ajustado (QLoRA)", zorder=3)
    for i, (a, b) in enumerate(zip(vb, vf)):
        ax.text(i - w/2, a + 2, br(a), ha="center", fontsize=8.5, color="#4a524a")
        ax.text(i + w/2, b + 2, br(b), ha="center", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(rotulos, fontsize=8.8)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=8)
    ax.grid(axis="y", color="#eceee9", lw=.7, zorder=0)
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.set_title(titulo, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)

fig, ax = plt.subplots(figsize=(7.4, 2.9))
k = [("JSON no formato\nexigido", "schema_ok"), ("Acerto\npor campo", "acerto_campos"), ("Documento\n100% correto", "documento_exato"), ("Valores\ncoerentes", "valores_coerentes")]
barras(ax, [a for a, _ in k], [B["total"][c] for _, c in k], [F["total"][c] for _, c in k], "Mesmos 100 documentos, mesma instrução, mesma quantização")
ax.legend(frameon=False, fontsize=8.8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
plt.tight_layout(); plt.savefig("g_principal.png", dpi=220); plt.close()

fig, ax = plt.subplots(figsize=(7.4, 2.6))
k = [("Layouts vistos\nno treino (50)", "modelos_vistos"), ("Layouts NUNCA\nvistos (50)", "modelos_novos")]
barras(ax, [a for a, _ in k], [B[c]["documento_exato"] for _, c in k], [F[c]["documento_exato"] for _, c in k], "Documento 100% correto: generalização para layouts novos")
ax.legend(frameon=False, fontsize=8.8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
plt.tight_layout(); plt.savefig("g_layouts.png", dpi=220); plt.close()

campos = list(B["total"]["acerto_por_campo"])
nomes = {"tipo_documento": "tipo", "numero": "número", "data_emissao": "data", "prestador_nome": "prestador", "prestador_cnpj": "CNPJ", "tomador_nome": "tomador",
         "descricao_servico": "descrição", "valor_servicos": "valor bruto", "retencoes": "retenções", "valor_liquido": "valor líquido", "forma_pagamento": "pagamento"}
fig, ax = plt.subplots(figsize=(7.4, 2.8))
barras(ax, [nomes[c] for c in campos], [B["total"]["acerto_por_campo"][c] for c in campos], [F["total"]["acerto_por_campo"][c] for c in campos], "Acerto por campo")
for t in ax.texts: t.set_fontsize(6.6)
ax.legend(frameon=False, fontsize=8.8, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
ax.set_xticklabels([nomes[c] for c in campos], fontsize=8, rotation=0)
plt.tight_layout(); plt.savefig("g_campos.png", dpi=220); plt.close()

h = json.load(open("../../results/historico_treino.json"))
tr = [(x["step"], x["loss"]) for x in h if "loss" in x]; va = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
fig, ax = plt.subplots(figsize=(3.6, 2.3))
ax.plot(*zip(*tr), color=INK, lw=1.8, label="treino"); ax.plot(*zip(*va), "o-", color="#7a9c05", lw=1.6, ms=4, label="validação")
ax.set_xlabel("passo", fontsize=8.5); ax.set_ylabel("perda", fontsize=8.5); ax.tick_params(labelsize=7.5, length=0)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(color="#eceee9", lw=.7); ax.legend(frameon=False, fontsize=8)
ax.set_title("Curva de perda (100 passos, 26 min)", loc="left", fontsize=9.5, fontweight="bold", color=INK)
plt.tight_layout(); plt.savefig("g_perda.png", dpi=220); plt.close()
print("ok")
