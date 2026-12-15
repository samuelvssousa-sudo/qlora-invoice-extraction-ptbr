"""
Gerador do dataset de extração de recibos e notas fiscais de serviço (NFS-e).

Princípio: o GABARITO vem primeiro. O código sorteia um registro estruturado (a resposta certa)
e só depois "escreve" o documento a partir dele. O rótulo, portanto, está sempre correto.

Variação para o modelo não decorar o molde:
  - 10 modelos de documento (6 usados no treino, 4 reservados só para o teste);
  - datas, valores e CNPJ escritos de formas diferentes;
  - campos ausentes (o modelo deve devolver null, não inventar);
  - ruído de OCR em parte dos documentos.

Uso:  python generator/gerar_dataset.py            (gera data/*.parquet)
Todos os nomes, CNPJs e valores são fictícios.
"""
import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEMENTE = 2026
RAIZ = Path(__file__).resolve().parent.parent
DIR_DADOS = RAIZ / "data"

N_TREINO, N_VALIDACAO, N_TESTE_VISTOS, N_TESTE_NOVOS = 1600, 200, 150, 150
MODELOS_VISTOS = ["nfse_formal", "recibo_classico", "email_cobranca", "nfse_compacta", "recibo_manuscrito_ocr", "mensagem_whatsapp"]
MODELOS_NOVOS = ["tabela_pipes", "nfse_prefeitura_antiga", "recibo_autonomo_longo", "fatura_ingles_misto"]
CAMPOS = ["tipo_documento", "numero", "data_emissao", "prestador_nome", "prestador_cnpj", "tomador_nome",
          "descricao_servico", "valor_servicos", "retencoes", "valor_liquido", "forma_pagamento"]

# ---------------------------------------------------------------- vocabulário fictício
PRENOMES = ["Ana", "Bruno", "Carla", "Diego", "Eduarda", "Felipe", "Gabriela", "Henrique", "Isabela", "João", "Larissa", "Marcos",
            "Natália", "Otávio", "Patrícia", "Rafael", "Sabrina", "Tiago", "Vanessa", "Wagner", "Yasmin", "Lucas", "Renata", "Paulo"]
SOBRENOMES = ["Almeida", "Barbosa", "Cardoso", "Duarte", "Esteves", "Ferraz", "Gouveia", "Holanda", "Igreja", "Junqueira", "Lacerda",
              "Macedo", "Nogueira", "Pacheco", "Queiroz", "Rezende", "Siqueira", "Teixeira", "Valadares", "Xavier", "Moura", "Prado"]
RAMOS = [("Contabilidade", ["Serviços de contabilidade referentes ao mês de {mes}", "Escrituração fiscal e folha de pagamento — competência {mes}", "Consultoria tributária"]),
         ("Tecnologia", ["Desenvolvimento de sistema web — etapa {n}", "Manutenção mensal do site institucional", "Suporte técnico em informática ({h} horas)", "Licenciamento e implantação de software"]),
         ("Engenharia", ["Projeto estrutural de residência unifamiliar", "Laudo técnico de vistoria predial", "Acompanhamento de obra — medição {n}"]),
         ("Marketing", ["Gestão de redes sociais — {mes}", "Criação de identidade visual", "Campanha de tráfego pago — {mes}"]),
         ("Limpeza", ["Serviços de limpeza e conservação — {mes}", "Limpeza pós-obra", "Higienização de estofados"]),
         ("Advocacia", ["Honorários advocatícios — processo trabalhista", "Consultoria jurídica empresarial — {mes}", "Elaboração de contrato social"]),
         ("Manutenção", ["Manutenção preventiva de ar-condicionado", "Reparo elétrico em quadro de distribuição", "Pintura de fachada comercial"]),
         ("Saúde", ["Atendimento de fisioterapia ocupacional — {n} sessões", "Avaliação ergonômica do posto de trabalho", "Exames admissionais ({n} colaboradores)"]),
         ("Treinamento", ["Treinamento em Excel avançado ({h} horas)", "Palestra sobre segurança do trabalho", "Curso de atendimento ao cliente"]),
         ("Transporte", ["Frete de mercadorias — rota {cidade}", "Serviço de motoboy — {mes}", "Mudança comercial"])]
SUFIXOS = ["Ltda.", "ME", "EIRELI", "S.A.", "Serviços Ltda.", "Soluções ME", "& Associados", "Consultoria Ltda."]
NOMES_FANTASIA = ["Aurora", "Horizonte", "Ponto Certo", "Vértice", "Alfa", "Nova Era", "Prisma", "Atlas", "Raiz", "Farol", "Delta", "Primor", "Sigma", "Bússola"]
CIDADES = ["Campinas", "Santos", "Belo Horizonte", "Curitiba", "Recife", "Goiânia", "Salvador", "Fortaleza", "Ribeirão Preto", "Joinville"]
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
PAGAMENTOS = {"pix": ["PIX", "Pix", "via pix", "transferência PIX"], "boleto": ["boleto bancário", "boleto", "Boleto"],
              "transferencia": ["transferência bancária", "TED", "depósito em conta"], "cartao": ["cartão de crédito", "cartão"],
              "dinheiro": ["dinheiro", "dinheiro em espécie"]}

# ---------------------------------------------------------------- utilitários de formato
def cnpj_valido(rng):
    base = [rng.randint(0, 9) for _ in range(8)] + [0, 0, 0, 1]
    def dv(nums, pesos):
        s = sum(n * p for n, p in zip(nums, pesos)) % 11
        return 0 if s < 2 else 11 - s
    d1 = dv(base, [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2])
    d2 = dv(base + [d1], [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2])
    return "".join(map(str, base + [d1, d2]))

def cnpj_mascara(c):
    return f"{c[:2]}.{c[2:5]}.{c[5:8]}/{c[8:12]}-{c[12:]}"

def brl(v, estilo):
    inteiro, cent = f"{v:.2f}".split(".")
    mil = f"{int(inteiro):,}".replace(",", ".")
    return {"padrao": f"R$ {mil},{cent}", "colado": f"R${mil},{cent}", "sem_simbolo": f"{mil},{cent}",
            "sem_milhar": f"R$ {inteiro},{cent}", "reais": f"{mil},{cent} reais"}[estilo]

def data_txt(d, estilo):
    return {"barra": d.strftime("%d/%m/%Y"), "extenso": f"{d.day} de {MESES[d.month - 1]} de {d.year}", "traco": d.strftime("%d-%m-%Y"),
            "curta": d.strftime("%d/%m/%y"), "iso": d.isoformat(), "ponto": d.strftime("%d.%m.%Y")}[estilo]

def ruido_ocr(texto, rng, intensidade):
    """Troca letras parecidas e bagunça espaços, sem tocar em dígitos (o gabarito numérico continua válido)."""
    trocas = {"o": "0", "O": "0", "l": "1", "I": "l", "e": "c", "a": "o", "m": "rn", "S": "5", "B": "8"}
    out = []
    for palavra in re.split(r"(\s+)", texto):
        if palavra.strip() and not re.search(r"\d", palavra) and rng.random() < intensidade:
            i = rng.randrange(len(palavra))
            ch = palavra[i]
            if ch in trocas:
                palavra = palavra[:i] + trocas[ch] + palavra[i + 1:]
        out.append(palavra)
    t = "".join(out)
    if rng.random() < 0.5:
        t = re.sub(r" ", lambda m: "  " if rng.random() < 0.08 else " ", t)
    return t

# ---------------------------------------------------------------- registro (o gabarito)
def sortear_registro(rng):
    ramo, servicos = rng.choice(RAMOS)
    prestador_pj = rng.random() < 0.8
    nome_pessoa = lambda: f"{rng.choice(PRENOMES)} {rng.choice(SOBRENOMES)} {rng.choice(SOBRENOMES)}" if rng.random() < 0.4 else f"{rng.choice(PRENOMES)} {rng.choice(SOBRENOMES)}"
    prestador = f"{rng.choice(NOMES_FANTASIA)} {ramo} {rng.choice(SUFIXOS)}" if prestador_pj else nome_pessoa()
    tomador = f"{rng.choice(NOMES_FANTASIA)} {rng.choice(['Comércio', 'Indústria', 'Distribuidora', 'Clínica', 'Escola', 'Restaurante', 'Imobiliária'])} {rng.choice(SUFIXOS)}" if rng.random() < 0.7 else nome_pessoa()
    tipo = "nfse" if prestador_pj and rng.random() < 0.6 else "recibo"
    emissao = date(2025, 1, 1) + timedelta(days=rng.randrange(0, 700))
    descricao = rng.choice(servicos).format(mes=f"{MESES[rng.randrange(12)]}/{rng.choice([2025, 2026])}", n=rng.randint(1, 12), h=rng.choice([8, 12, 16, 20, 40]), cidade=rng.choice(CIDADES))
    valor = round(rng.choice([rng.uniform(80, 900), rng.uniform(900, 6000), rng.uniform(6000, 48000)]), 2)
    if rng.random() < 0.25:
        valor = float(round(valor, -1))
    retencoes = None
    if tipo == "nfse" and rng.random() < 0.55:
        retencoes = round(valor * rng.choice([0.015, 0.0465, 0.0615, 0.11, 0.02]), 2)
    pagamento = rng.choice(list(PAGAMENTOS)) if rng.random() < 0.75 else None
    return {
        "tipo_documento": tipo,
        "numero": (str(rng.randint(1, 99999)).zfill(rng.choice([0, 6, 8])) if tipo == "nfse" or rng.random() < 0.5 else None),
        "data_emissao": emissao.isoformat() if rng.random() < 0.93 else None,
        "prestador_nome": prestador,
        "prestador_cnpj": cnpj_valido(rng) if prestador_pj and rng.random() < 0.9 else None,
        "tomador_nome": tomador if rng.random() < 0.9 else None,
        "descricao_servico": descricao,
        "valor_servicos": valor,
        "retencoes": retencoes,
        "valor_liquido": round(valor - (retencoes or 0), 2),
        "forma_pagamento": pagamento,
    }

# ---------------------------------------------------------------- modelos de documento
def _fmt(r, rng):
    """Escolhe, para cada documento, um estilo de data, valor, CNPJ e pagamento."""
    est_v = rng.choice(["padrao", "padrao", "colado", "sem_simbolo", "sem_milhar", "reais"])
    est_d = rng.choice(["barra", "barra", "extenso", "traco", "curta", "ponto"])
    d = date.fromisoformat(r["data_emissao"]) if r["data_emissao"] else None
    return {
        "v": lambda x: brl(x, est_v),
        "data": data_txt(d, est_d) if d else None,
        "cnpj": (cnpj_mascara(r["prestador_cnpj"]) if rng.random() < 0.7 else r["prestador_cnpj"]) if r["prestador_cnpj"] else None,
        "pag": rng.choice(PAGAMENTOS[r["forma_pagamento"]]) if r["forma_pagamento"] else None,
        "cidade": rng.choice(CIDADES),
    }

def _linhas(*itens):
    return "\n".join(x for x in itens if x)

def m_nfse_formal(r, rng):
    f = _fmt(r, rng)
    nfse = r["tipo_documento"] == "nfse"
    return _linhas("PREFEITURA MUNICIPAL DE " + f["cidade"].upper() if nfse else r["prestador_nome"].upper(),
                   "NOTA FISCAL DE SERVIÇOS ELETRÔNICA - NFS-e" if nfse else "RECIBO DE PRESTAÇÃO DE SERVIÇOS",
                   f"Número {'da Nota' if nfse else 'do Recibo'}: {r['numero']}" if r["numero"] else None, f"Data e Hora de Emissão: {f['data']} 10:{rng.randint(10, 59)}" if f["data"] else None,
                   "PRESTADOR DE SERVIÇOS", f"Razão Social: {r['prestador_nome']}", f"CPF/CNPJ: {f['cnpj']}" if f["cnpj"] else None,
                   "TOMADOR DE SERVIÇOS", f"Nome/Razão Social: {r['tomador_nome']}" if r["tomador_nome"] else None,
                   "DISCRIMINAÇÃO DOS SERVIÇOS", r["descricao_servico"],
                   f"VALOR TOTAL DOS SERVIÇOS = {f['v'](r['valor_servicos'])}",
                   f"Retenções federais (PIS/COFINS/CSLL/IR): {f['v'](r['retencoes'])}" if r["retencoes"] else None,
                   f"VALOR LÍQUIDO DA NOTA = {f['v'](r['valor_liquido'])}",
                   f"Condição de pagamento: {f['pag']}" if f["pag"] else None)

def m_recibo_classico(r, rng):
    f = _fmt(r, rng)
    corpo = f"Recebi(emos) de {r['tomador_nome'] or 'cliente'} a importância de {f['v'](r['valor_liquido'])} referente a {r['descricao_servico'].lower()}"
    if r["retencoes"]:
        corpo += f" (valor bruto {f['v'](r['valor_servicos'])}, com retenção de {f['v'](r['retencoes'])})"
    corpo += (f", pago em {f['pag']}." if f["pag"] else ".")
    return _linhas(f"RECIBO{' Nº ' + r['numero'] if r['numero'] else ''}", f"Valor: {f['v'](r['valor_liquido'])}", corpo,
                   "Para clareza, firmo o presente.", f"{f['cidade']}, {f['data']}." if f["data"] else None, r["prestador_nome"],
                   f"CNPJ {f['cnpj']}" if f["cnpj"] else None)

def m_email_cobranca(r, rng):
    f = _fmt(r, rng)
    saud = rng.choice(["Olá", "Bom dia", "Prezados", "Boa tarde"])
    return _linhas(f"Assunto: {'NFS-e' if r['tipo_documento'] == 'nfse' else 'Recibo'}{' ' + r['numero'] if r['numero'] else ''} - {r['prestador_nome']}",
                   f"{saud}, {r['tomador_nome'] or 'tudo bem'}!", "",
                   f"Segue {'a nota fiscal' if r['tipo_documento'] == 'nfse' else 'o recibo'} referente a {r['descricao_servico'].lower()}"
                   + (f", emitid{'a' if r['tipo_documento'] == 'nfse' else 'o'} em {f['data']}" if f["data"] else "") + ".",
                   f"Valor dos serviços: {f['v'](r['valor_servicos'])}" + (f" | retenções: {f['v'](r['retencoes'])}" if r["retencoes"] else ""),
                   f"Total a pagar: {f['v'](r['valor_liquido'])}", f"Forma de pagamento: {f['pag']}" if f["pag"] else None, "",
                   "Atenciosamente,", r["prestador_nome"], f"CNPJ: {f['cnpj']}" if f["cnpj"] else None)

def m_nfse_compacta(r, rng):
    f = _fmt(r, rng)
    rot = "NFS-e" if r["tipo_documento"] == "nfse" else "RECIBO"
    partes = [f"{rot} {r['numero']}" if r["numero"] else rot,
              f"Emissão {f['data']}" if f["data"] else None, f"Prest.: {r['prestador_nome']}", f"CNPJ {f['cnpj']}" if f["cnpj"] else None,
              f"Tom.: {r['tomador_nome']}" if r["tomador_nome"] else None, f"Serv.: {r['descricao_servico']}",
              f"Vl. serv. {f['v'](r['valor_servicos'])}", f"Ret. {f['v'](r['retencoes'])}" if r["retencoes"] else None,
              f"Vl. líq. {f['v'](r['valor_liquido'])}", f"Pgto: {f['pag']}" if f["pag"] else None]
    return " ; ".join(p for p in partes if p)

def m_recibo_manuscrito_ocr(r, rng):
    texto = m_recibo_classico(r, rng)
    texto = texto.replace("\n", rng.choice([" ", "\n", "  "]))
    return ruido_ocr(texto, rng, 0.18)

def m_mensagem_whatsapp(r, rng):
    f = _fmt(r, rng)
    return _linhas(f"oi, tudo certo? mensagem para {r['tomador_nome']}" if r["tomador_nome"] else "oi, tudo certo?",
                   f"passando {'a nota fiscal' if r['tipo_documento'] == 'nfse' else 'o recibo'} do serviço ({r['descricao_servico'].lower()})",
                   f"nº {r['numero']}" if r["numero"] else None, f"data: {f['data']}" if f["data"] else None,
                   f"valor {f['v'](r['valor_servicos'])}" + (f", descontando {f['v'](r['retencoes'])} de retenção fica {f['v'](r['valor_liquido'])}" if r["retencoes"] else ""),
                   f"pagamento: {f['pag']}" if f["pag"] else None,
                   f"{r['prestador_nome']}" + (f" - cnpj {f['cnpj']}" if f["cnpj"] else ""))

# --- modelos que só aparecem no teste (medem generalização para layouts nunca vistos)
def m_tabela_pipes(r, rng):
    f = _fmt(r, rng)
    linhas = [("Documento", "NFS-e" if r["tipo_documento"] == "nfse" else "Recibo"), ("Nº", r["numero"]), ("Emitido em", f["data"]),
              ("Fornecedor", r["prestador_nome"]), ("CNPJ fornecedor", f["cnpj"]), ("Cliente", r["tomador_nome"]),
              ("Item", r["descricao_servico"]), ("Subtotal", f["v"](r["valor_servicos"])),
              ("(-) Impostos retidos", f["v"](r["retencoes"]) if r["retencoes"] else None), ("Total líquido", f["v"](r["valor_liquido"])), ("Meio de pagto", f["pag"])]
    return "| Campo | Valor |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in linhas if v)

def m_nfse_prefeitura_antiga(r, rng):
    f = _fmt(r, rng)
    t = _linhas("*** RPS - RECIBO PROVISÓRIO DE SERVIÇOS ***" if r["tipo_documento"] == "nfse" else "*** COMPROVANTE DE PRESTAÇÃO DE SERVIÇO ***",
                f"RPS NUM.....: {r['numero']}" if r["numero"] else None, f"DT EMISSAO..: {f['data']}" if f["data"] else None,
                f"EMITENTE....: {r['prestador_nome'].upper()}", f"CNPJ/MF.....: {f['cnpj']}" if f["cnpj"] else None,
                f"DESTINATARIO: {r['tomador_nome'].upper()}" if r["tomador_nome"] else None, f"SERVICO.....: {r['descricao_servico'].upper()}",
                f"VLR BRUTO...: {f['v'](r['valor_servicos'])}", f"DEDUCOES....: {f['v'](r['retencoes'])}" if r["retencoes"] else None,
                f"VLR LIQUIDO.: {f['v'](r['valor_liquido'])}", f"FORMA PGTO..: {f['pag'].upper()}" if f["pag"] else None)
    return ruido_ocr(t, rng, 0.06)

def m_recibo_autonomo_longo(r, rng):
    f = _fmt(r, rng)
    p = ["RECIBO DE PRESTAÇÃO DE SERVIÇOS." if r["tipo_documento"] == "recibo" else "DECLARAÇÃO REFERENTE À NFS-e.",
         f"Eu, {r['prestador_nome']}" + (f", inscrito(a) no CNPJ sob o nº {f['cnpj']}" if f["cnpj"] else "") + ",",
         f"declaro para os devidos fins que prestei a {r['tomador_nome'] or 'contratante'} os seguintes serviços: {r['descricao_servico'].lower()}.",
         f"Pelos serviços, foi acordado o valor de {f['v'](r['valor_servicos'])}" + (f", do qual foram retidos {f['v'](r['retencoes'])} a título de tributos" if r["retencoes"] else "") + f", restando o valor líquido de {f['v'](r['valor_liquido'])}",
         (f", que declaro ter recebido (forma de pagamento: {f['pag']})." if f["pag"] else ", que declaro ter recebido."),
         f"Número do documento: {r['numero']}." if r["numero"] else "",
         f"{f['cidade']}, {f['data']}." if f["data"] else ""]
    return " ".join(x for x in p if x).replace(" ,", ",")

def m_fatura_ingles_misto(r, rng):
    f = _fmt(r, rng)
    return _linhas(f"INVOICE / {'NOTA FISCAL' if r['tipo_documento'] == 'nfse' else 'RECIBO'}", f"Invoice #: {r['numero']}" if r["numero"] else None,
                   f"Date / Data: {f['data']}" if f["data"] else None, f"From / Prestador: {r['prestador_nome']}" + (f" (CNPJ {f['cnpj']})" if f["cnpj"] else ""),
                   f"Bill to / Tomador: {r['tomador_nome']}" if r["tomador_nome"] else None, f"Description: {r['descricao_servico']}",
                   f"Amount / Valor: {f['v'](r['valor_servicos'])}", f"Withholding taxes / Retenções: {f['v'](r['retencoes'])}" if r["retencoes"] else None,
                   f"Net total / Total líquido: {f['v'](r['valor_liquido'])}", f"Payment / Pagamento: {f['pag']}" if f["pag"] else None)

RENDER = {n: globals()[f"m_{n}"] for n in MODELOS_VISTOS + MODELOS_NOVOS}

# ---------------------------------------------------------------- controle de qualidade do gabarito
def _norm(t):
    import unicodedata
    t = unicodedata.normalize("NFD", str(t).lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", t.replace("0", "o").replace("1", "l").replace("5", "s").replace("8", "b").replace("rn", "m").replace("c", "e").replace("a", "o").replace("i", "l"))

def _valor_no_texto(v, texto):
    so_digitos = re.sub(r"[^0-9]", "", texto)
    return f"{v:.2f}".replace(".", "") in so_digitos

def verificar_derivavel(reg, texto):
    """Todo campo preenchido no gabarito precisa estar escrito no texto. Devolve a lista de campos que não estão."""
    faltando = []
    digitos = re.sub(r"[^0-9]", "", texto)
    if reg["numero"] and reg["numero"] not in texto: faltando.append("numero")
    if reg["prestador_cnpj"] and reg["prestador_cnpj"] not in digitos: faltando.append("prestador_cnpj")
    for campo in ["prestador_nome", "tomador_nome", "descricao_servico"]:
        if reg[campo] and _norm(reg[campo]) not in _norm(texto): faltando.append(campo)
    for campo in ["valor_servicos", "valor_liquido", "retencoes"]:
        if reg[campo] is not None and not _valor_no_texto(reg[campo], texto): faltando.append(campo)
    if reg["data_emissao"]:
        d = date.fromisoformat(reg["data_emissao"])
        if not (str(d.year) in texto or d.strftime("%y") in texto): faltando.append("data_emissao")
    if reg["forma_pagamento"] and not any(_norm(x) in _norm(texto) for x in PAGAMENTOS[reg["forma_pagamento"]]): faltando.append("forma_pagamento")
    tipo_txt = _norm(texto)
    if reg["tipo_documento"] == "nfse" and not any(k in tipo_txt for k in [_norm("nfs-e"), _norm("nota fiscal"), _norm("rps")]): faltando.append("tipo_documento")
    if reg["tipo_documento"] == "recibo" and not any(k in tipo_txt for k in [_norm("recibo"), _norm("recebi"), _norm("comprovante")]): faltando.append("tipo_documento")
    return faltando

# ---------------------------------------------------------------- montagem do dataset
def gerar(n, modelos, rng, prefixo, vistos_textos):
    linhas = []
    while len(linhas) < n:
        reg = sortear_registro(rng)
        so_recibo = {"recibo_classico", "recibo_manuscrito_ocr"}  # modelos que só fazem sentido para recibo
        compativeis = [m for m in modelos if reg["tipo_documento"] == "recibo" or m not in so_recibo]
        modelo = rng.choice(compativeis)
        texto = RENDER[modelo](reg, rng).strip()
        if texto in vistos_textos:
            continue
        faltando = verificar_derivavel(reg, texto)
        if faltando:
            raise ValueError(f"Gabarito não derivável do texto ({modelo}): {faltando}\n{texto}\n{reg}")
        vistos_textos.add(texto)
        linhas.append({"id": f"{prefixo}-{len(linhas) + 1:05d}", "modelo_documento": modelo, "modelo_visto_no_treino": modelo in MODELOS_VISTOS,
                       "texto": texto, "saida_json": json.dumps(reg, ensure_ascii=False), "n_campos_nulos": sum(v is None for v in reg.values())})
    return pd.DataFrame(linhas)

def main():
    rng = random.Random(SEMENTE)
    DIR_DADOS.mkdir(exist_ok=True)
    vistos = set()
    partes = {
        "treino": gerar(N_TREINO, MODELOS_VISTOS, rng, "tr", vistos),
        "validacao": gerar(N_VALIDACAO, MODELOS_VISTOS, rng, "va", vistos),
        "teste": pd.concat([gerar(N_TESTE_VISTOS, MODELOS_VISTOS, rng, "tv", vistos), gerar(N_TESTE_NOVOS, MODELOS_NOVOS, rng, "tn", vistos)], ignore_index=True),
    }
    # Conjunto rápido de avaliação: 100 documentos do teste (50 de layouts vistos, 50 de layouts nunca vistos),
    # distribuídos igualmente entre os layouts. Cabe na sessão gratuita do Colab; o teste completo fica opcional.
    teste = partes["teste"]
    marcados = set()
    for vistos, alvo in [(True, 50), (False, 50)]:
        grupos = {m: list(g.index) for m, g in teste[teste.modelo_visto_no_treino == vistos].groupby("modelo_documento")}
        for g in grupos.values():
            rng.shuffle(g)
        i = 0
        while sum(1 for x in marcados if teste.loc[x, "modelo_visto_no_treino"] == vistos) < alvo:
            for m in sorted(grupos):
                if i < len(grupos[m]) and sum(1 for x in marcados if teste.loc[x, "modelo_visto_no_treino"] == vistos) < alvo:
                    marcados.add(grupos[m][i])
            i += 1
    teste["conjunto_rapido"] = teste.index.isin(marcados)
    for nome in ["treino", "validacao"]:
        partes[nome]["conjunto_rapido"] = False
    for nome, df in partes.items():
        df.to_parquet(DIR_DADOS / f"{nome}.parquet", index=False)
        print(f"{nome:10s} {len(df):5d} exemplos · modelos: {dict(df.modelo_documento.value_counts())}")
    rap = partes["teste"][partes["teste"].conjunto_rapido]
    print(f"conjunto rápido: {len(rap)} documentos · {dict(rap.modelo_documento.value_counts())}")
    print(f"Arquivos em {DIR_DADOS}")

if __name__ == "__main__":
    main()
