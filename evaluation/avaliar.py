"""
Avaliação quantitativa da extração: compara as respostas de um ou mais modelos com o gabarito.

Uso:
  python evaluation/avaliar.py --predicoes results/predicoes_base.jsonl results/predicoes_finetuned.jsonl

Cada arquivo de predições é um JSONL com {"id": ..., "resposta": "<texto bruto gerado pelo modelo>"}.

Métricas:
  json_valido        resposta contém um JSON que pode ser lido
  schema_ok          JSON com exatamente os 11 campos e tipos corretos
  acerto_campos      % de campos corretos (11 campos × documentos), regras de comparação por campo abaixo
  documento_exato    % de documentos com os 11 campos corretos
  valores_coerentes  % de respostas em que valor_servicos − retenções = valor_líquido
  campos_inventados  campo preenchido quando o gabarito é null (alucinação)
  campos_omitidos    campo null quando o gabarito tem valor
  (resposta sem JSON legível: todos os campos contam como erro)
  cnpj_valido        % dos CNPJs devolvidos com dígito verificador válido
Tudo é calculado no total e separado entre modelos de documento vistos e NÃO vistos no treino.
"""
import argparse
import difflib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
CAMPOS = ["tipo_documento", "numero", "data_emissao", "prestador_nome", "prestador_cnpj", "tomador_nome",
          "descricao_servico", "valor_servicos", "retencoes", "valor_liquido", "forma_pagamento"]
TEXTO_LIVRE = {"prestador_nome": 0.92, "tomador_nome": 0.92, "descricao_servico": 0.85}  # similaridade mínima
NUMERICOS = {"valor_servicos", "retencoes", "valor_liquido"}
ENUMS = {"tipo_documento": {"nfse", "recibo"}, "forma_pagamento": {"pix", "boleto", "transferencia", "cartao", "dinheiro"}}


# ------------------------------------------------------------------ leitura da resposta
def extrair_json(texto):
    """Extrai o primeiro objeto JSON da resposta (aceita cercas ```json e texto em volta)."""
    if texto is None:
        return None
    t = str(texto).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        o = json.loads(t)
        return o if isinstance(o, dict) else None
    except Exception:
        pass
    ini = t.find("{")
    while ini >= 0:
        prof = 0
        for i in range(ini, len(t)):
            if t[i] == "{": prof += 1
            elif t[i] == "}":
                prof -= 1
                if prof == 0:
                    try:
                        o = json.loads(t[ini:i + 1])
                        return o if isinstance(o, dict) else None
                    except Exception:
                        break
        ini = t.find("{", ini + 1)
    return None


def schema_ok(o):
    if set(o.keys()) != set(CAMPOS):
        return False
    for c in CAMPOS:
        v = o[c]
        if v is None:
            continue
        if c in NUMERICOS and not isinstance(v, (int, float)):
            return False
        if c not in NUMERICOS and not isinstance(v, str):
            return False
        if c in ENUMS and v not in ENUMS[c]:
            return False
    return True


# ------------------------------------------------------------------ comparação por campo
def normalizar(t):
    t = unicodedata.normalize("NFD", str(t).lower()).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t)).strip()


def como_numero(v):
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = re.sub(r"[^0-9,.-]", "", v)
        if "," in s:
            s = s.replace(".", "").replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def comparar(campo, gab, pred):
    """Devolve 'ok', 'inventado', 'omitido' ou 'errado'."""
    vazio = lambda x: x is None or (isinstance(x, str) and not x.strip())
    if vazio(gab):
        return "ok" if vazio(pred) else "inventado"
    if vazio(pred):
        return "omitido"
    if campo in NUMERICOS:
        p = como_numero(pred)
        return "ok" if p is not None and abs(p - float(gab)) <= 0.01 else "errado"
    if campo == "prestador_cnpj":
        return "ok" if re.sub(r"\D", "", str(pred)) == gab else "errado"
    if campo == "numero":
        return "ok" if re.sub(r"\s", "", str(pred)) == gab else "errado"
    if campo in TEXTO_LIVRE:
        a, b = normalizar(gab), normalizar(pred)
        return "ok" if a == b or difflib.SequenceMatcher(None, a, b).ratio() >= TEXTO_LIVRE[campo] else "errado"
    return "ok" if str(pred).strip().lower() == str(gab).lower() else "errado"


def cnpj_dv_valido(c):
    c = re.sub(r"\D", "", str(c))
    if len(c) != 14 or c == c[0] * 14:
        return False
    def dv(nums, pesos):
        s = sum(int(n) * p for n, p in zip(nums, pesos)) % 11
        return 0 if s < 2 else 11 - s
    return dv(c[:12], [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]) == int(c[12]) and dv(c[:13], [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]) == int(c[13])


# ------------------------------------------------------------------ avaliação de um conjunto
def avaliar_linha(gab, resposta):
    o = extrair_json(resposta)
    r = {"json_valido": o is not None, "schema_ok": bool(o) and schema_ok(o), "por_campo": {}}
    for c in CAMPOS:
        r["por_campo"][c] = comparar(c, gab[c], o.get(c)) if o else "sem_json"  # sem JSON, nenhum campo conta como certo
    r["documento_exato"] = all(v == "ok" for v in r["por_campo"].values())
    if o:
        vs, rt, vl = como_numero(o.get("valor_servicos")), como_numero(o.get("retencoes")) or 0.0, como_numero(o.get("valor_liquido"))
        r["valores_coerentes"] = vs is not None and vl is not None and abs(vs - rt - vl) <= 0.01
        r["cnpj_devolvido"] = o.get("prestador_cnpj") not in (None, "")
        r["cnpj_valido"] = r["cnpj_devolvido"] and cnpj_dv_valido(o.get("prestador_cnpj"))
    else:
        r["valores_coerentes"] = False
        r["cnpj_devolvido"] = False
        r["cnpj_valido"] = False
    return r


def agregar(linhas):
    n = len(linhas)
    if not n:
        return None
    pct = lambda k: round(100 * sum(l[k] for l in linhas) / n, 1)
    total_campos = n * len(CAMPOS)
    todos = [v for l in linhas for v in l["por_campo"].values()]
    cnpjs = [l for l in linhas if l["cnpj_devolvido"]]
    return {
        "n": n,
        "json_valido": pct("json_valido"),
        "schema_ok": pct("schema_ok"),
        "acerto_campos": round(100 * todos.count("ok") / total_campos, 1),
        "documento_exato": pct("documento_exato"),
        "valores_coerentes": pct("valores_coerentes"),
        "campos_inventados": todos.count("inventado"),
        "campos_omitidos": todos.count("omitido"),
        "campos_errados": todos.count("errado"),
        "campos_sem_json": todos.count("sem_json"),
        "cnpj_valido": round(100 * sum(l["cnpj_valido"] for l in cnpjs) / len(cnpjs), 1) if cnpjs else None,
        "acerto_por_campo": {c: round(100 * sum(l["por_campo"][c] == "ok" for l in linhas) / n, 1) for c in CAMPOS},
    }


def avaliar_arquivo(teste, arq_pred):
    preds = {}
    for linha in Path(arq_pred).read_text(encoding="utf-8").splitlines():
        if linha.strip():
            x = json.loads(linha)
            preds[x["id"]] = x.get("resposta")
    faltando = [i for i in teste["id"] if i not in preds]
    linhas = []
    for _, row in teste.iterrows():
        r = avaliar_linha(json.loads(row["saida_json"]), preds.get(row["id"]))
        r["id"], r["visto"], r["modelo_documento"] = row["id"], bool(row["modelo_visto_no_treino"]), row["modelo_documento"]
        linhas.append(r)
    return {
        "arquivo": str(arq_pred), "predicoes_faltando": len(faltando),
        "total": agregar(linhas),
        "modelos_vistos": agregar([l for l in linhas if l["visto"]]),
        "modelos_novos": agregar([l for l in linhas if not l["visto"]]),
        "por_modelo_documento": {m: agregar([l for l in linhas if l["modelo_documento"] == m]) for m in sorted(teste["modelo_documento"].unique())},
    }, linhas


def tabela_markdown(resultados):
    nomes = list(resultados)
    L = ["| Métrica | " + " | ".join(nomes) + " |", "|---|" + "---:|" * len(nomes)]
    linhas = [("JSON válido (%)", "json_valido"), ("Schema correto (%)", "schema_ok"), ("Acerto por campo (%)", "acerto_campos"),
              ("Documento 100% correto (%)", "documento_exato"), ("Valores coerentes (%)", "valores_coerentes"), ("CNPJ com DV válido (%)", "cnpj_valido"),
              ("Campos inventados", "campos_inventados"), ("Campos omitidos", "campos_omitidos"), ("Campos errados", "campos_errados")]
    for rot, k in linhas:
        L.append(f"| {rot} | " + " | ".join(str(resultados[n]["total"][k]) for n in nomes) + " |")
    L.append(f"| Documento 100% correto — layouts vistos (%) | " + " | ".join(str(resultados[n]["modelos_vistos"]["documento_exato"]) for n in nomes) + " |")
    L.append(f"| Documento 100% correto — layouts NUNCA vistos (%) | " + " | ".join(str(resultados[n]["modelos_novos"]["documento_exato"]) for n in nomes) + " |")
    L += ["", "**Acerto por campo (%)**", "", "| Campo | " + " | ".join(nomes) + " |", "|---|" + "---:|" * len(nomes)]
    for c in CAMPOS:
        L.append(f"| {c} | " + " | ".join(str(resultados[n]["total"]["acerto_por_campo"][c]) for n in nomes) + " |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teste", default=str(RAIZ / "data" / "teste.parquet"))
    ap.add_argument("--predicoes", nargs="+", required=True, help="um ou mais arquivos JSONL de predições")
    ap.add_argument("--saida", default=str(RAIZ / "results" / "metricas.json"))
    ap.add_argument("--conjunto", choices=["auto", "rapido", "completo"], default="auto",
                    help="rapido = 100 documentos marcados (usado no Colab); auto = escolhe pelo que há nas predições")
    a = ap.parse_args()
    teste = pd.read_parquet(a.teste)
    ids_pred = set()
    for arq in a.predicoes:
        ids_pred |= {json.loads(l)["id"] for l in Path(arq).read_text(encoding="utf-8").splitlines() if l.strip()}
    rapido = set(teste.loc[teste["conjunto_rapido"], "id"]) if "conjunto_rapido" in teste else set()
    if a.conjunto == "rapido" or (a.conjunto == "auto" and rapido and ids_pred <= rapido):
        teste = teste[teste["id"].isin(rapido)].reset_index(drop=True)
        print(f"Avaliando o conjunto rápido: {len(teste)} documentos.")
    else:
        print(f"Avaliando o teste completo: {len(teste)} documentos.")
    resultados, detalhes = {}, {}
    for arq in a.predicoes:
        nome = Path(arq).stem.replace("predicoes_", "")
        resultados[nome], detalhes[nome] = avaliar_arquivo(teste, arq)
        if resultados[nome]["predicoes_faltando"]:
            print(f"Aviso: {arq} não tem predição para {resultados[nome]['predicoes_faltando']} documentos (contam como erro).")
    Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.saida).write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    md = tabela_markdown(resultados)
    Path(a.saida).with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    # erros documento a documento, para análise qualitativa
    linhas_erro = []
    for nome, ls in detalhes.items():
        for l in ls:
            for c, v in l["por_campo"].items():
                if v != "ok":
                    linhas_erro.append({"modelo": nome, "id": l["id"], "layout": l["modelo_documento"], "visto": l["visto"], "campo": c, "tipo_erro": v})
    pd.DataFrame(linhas_erro).to_csv(Path(a.saida).with_name("erros_por_campo.csv"), index=False)
    print(md)
    print(f"\nArquivos: {a.saida}, {Path(a.saida).with_suffix('.md')}, {Path(a.saida).with_name('erros_por_campo.csv')}")


if __name__ == "__main__":
    main()
