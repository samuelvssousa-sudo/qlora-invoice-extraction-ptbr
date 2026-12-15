"""Justificativa do fine-tuning (PDF na paleta #101810 / #b0e607 / #FFFFFF). Números lidos de results/."""
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image,
                                CondPageBreak, NextPageTemplate, KeepTogether)

FD = "/usr/share/fonts/truetype/crosextra/"
pdfmetrics.registerFont(TTFont("Carlito", FD + "Carlito-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Carlito-Bold", FD + "Carlito-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Carlito-Italic", FD + "Carlito-Italic.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Carlito", normal="Carlito", bold="Carlito-Bold", italic="Carlito-Italic", boldItalic="Carlito-Bold")

INK, LIME, WHITE = colors.HexColor("#101810"), colors.HexColor("#b0e607"), colors.white
INK2, MUTED, LINE, TINT = colors.HexColor("#4a524a"), colors.HexColor("#8a8f86"), colors.HexColor("#d8dcd4"), colors.HexColor("#f4f6f0")
W = A4[0] - 36 * mm

S = lambda n, **k: ParagraphStyle(n, fontName=k.pop("fontName", "Carlito"), fontSize=k.pop("fontSize", 10.2), leading=k.pop("leading", 14), textColor=k.pop("textColor", INK), **k)
body = S("b", spaceAfter=5)
h1 = S("h1", fontName="Carlito-Bold", fontSize=15, leading=19, spaceBefore=10, spaceAfter=6)
h2 = S("h2", fontName="Carlito-Bold", fontSize=11.5, leading=15, spaceBefore=6, spaceAfter=3)
cell = S("c", fontSize=8.8, leading=11)
cellb = S("cb", fontName="Carlito-Bold", fontSize=8.8, leading=11)
cellh = S("ch", fontName="Carlito-Bold", fontSize=8.8, leading=11, textColor=WHITE)
small = S("s", fontSize=8.4, leading=11, textColor=INK2)
lead = S("l", fontSize=11, leading=15.2)

M = json.load(open("../../results/metricas.json"))
C = json.load(open("../../results/config_treino.json"))
B, F = M["base"]["total"], M["finetuned"]["total"]
p = lambda x: (f"{x:.0f}%" if x == int(x) else f"{x:.1f}%").replace(".", ",")


def tabela(linhas, larguras, destaque_col=None):
    dados = [[Paragraph(str(c), cellh if i == 0 else (cellb if destaque_col is not None and j == destaque_col else cell)) for j, c in enumerate(l)] for i, l in enumerate(linhas)]
    t = Table(dados, colWidths=larguras, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), INK), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 1), (-1, -1), 0.4, LINE),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    for i in range(1, len(linhas)):
        if i % 2 == 0: st.append(("BACKGROUND", (0, i), (-1, i), TINT))
    t.setStyle(TableStyle(st))
    return t


def callout(par, fundo=INK):
    t = Table([[par]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), fundo), ("LINEBEFORE", (0, 0), (0, -1), 4, LIME),
                           ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
    return t


def kpis(itens):
    cel = []
    for v, r in itens:
        cel.append([Paragraph(v, S("kv", fontName="Carlito-Bold", fontSize=21, leading=24)), Paragraph(r, S("kr", fontSize=8.4, leading=10.5, textColor=INK2))])
    t = Table([cel], colWidths=[W / len(itens)] * len(itens))
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 2.5, LIME), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6)]))
    return t


def img(arq, largura):
    from PIL import Image as PI
    w, h = PI.open(arq).size
    return Image(arq, width=largura, height=largura * h / w)


def capa(c, d):
    pw, ph = A4
    c.saveState()
    c.setFillColor(INK); c.rect(0, ph - 92 * mm, pw, 92 * mm, stroke=0, fill=1)
    c.setFillColor(LIME); c.rect(18 * mm, ph - 92 * mm, 30 * mm, 2.2 * mm, stroke=0, fill=1)
    c.setFillColor(LIME); c.setFont("Carlito-Bold", 9.5); c.drawString(18 * mm, ph - 16 * mm, "ESTUDO DE CASO · FINE-TUNING DE LLM")
    c.setFillColor(colors.HexColor("#9aa398")); c.setFont("Carlito", 9); c.drawString(18 * mm, ph - 21 * mm, "QLoRA + LoRA · extração estruturada de documentos fiscais brasileiros")
    c.setFillColor(WHITE); c.setFont("Carlito-Bold", 26)
    c.drawString(18 * mm, ph - 42 * mm, "Por que fine-tuning?")
    c.setFont("Carlito", 15.5)
    c.drawString(18 * mm, ph - 52 * mm, "Justificativa para extrair dados de recibos e notas fiscais")
    c.drawString(18 * mm, ph - 59.5 * mm, "de serviço com um modelo pequeno ajustado")
    c.setFillColor(colors.HexColor("#9aa398")); c.setFont("Carlito", 9.5)
    c.drawString(18 * mm, ph - 78 * mm, f"Modelo {C['modelo_base']} · {C['quantizacao']} · Google Colab, {C['gpu']} · dados fictícios")
    rodape(c, d)
    c.restoreState()


def rodape(c, d):
    c.saveState()
    c.setFont("Carlito", 7.8); c.setFillColor(MUTED)
    c.drawString(18 * mm, 9 * mm, "Fine-tuning QLoRA · Extração de recibos e NFS-e")
    c.drawRightString(A4[0] - 18 * mm, 9 * mm, str(d.page))
    c.restoreState()


f = [NextPageTemplate("corpo")]
f.append(callout(Paragraph(
    f"<font color='#b0e607'><b>A decisão em uma frase.</b></font> <font color='white'>A tarefa é estreita, repetitiva e exige um formato "
    f"rígido com as convenções do domínio fiscal brasileiro. Com a mesma instrução, o modelo base acertou o documento inteiro em "
    f"<b>{p(B['documento_exato'])}</b> dos casos; depois de 26 minutos de fine-tuning QLoRA numa GPU gratuita, acertou <b>{p(F['documento_exato'])}</b>, "
    f"inventou dados {F['campos_inventados']} vez em vez de {B['campos_inventados']}, e cabe num adaptador de 74 MB que roda dentro da empresa.</font>", lead)))
f.append(Spacer(1, 9))
f.append(kpis([(p(F["documento_exato"]), f"documentos 100% corretos (base: {p(B['documento_exato'])})"),
               (p(F["schema_ok"]), f"no formato exigido (base: {p(B['schema_ok'])})"),
               (f"{F['campos_inventados']}", f"campo inventado em 1.100 (base: {B['campos_inventados']})"),
               ("1,2%", f"dos parâmetros treinados ({C['parametros_treinaveis'] / 1e6:.1f} milhões)".replace(".", ","))]))

f.append(Paragraph("1. O problema", h1))
f.append(Paragraph(
    "O setor de contas a pagar recebe recibos e notas fiscais de serviço por e-mail, PDF convertido em texto, mensagem e foto com OCR. "
    "Cada documento precisa virar um registro com 11 campos: tipo, número, data, prestador, CNPJ, tomador, descrição, valor bruto, retenções, "
    "valor líquido e forma de pagamento. Os layouts variam, as datas e os valores aparecem escritos de vários jeitos, e o lançamento errado "
    "custa caro: pagar o fornecedor errado ou registrar o valor bruto como líquido.", body))

f.append(Paragraph("2. Quando o fine-tuning é a escolha certa, e por que este domínio se encaixa", h1))
f.append(tabela([
    ["Critério para escolher fine-tuning", "Como aparece neste domínio"],
    ["A tarefa é estreita e se repete em alto volume", "Sempre os mesmos 11 campos, documento após documento"],
    ["O problema é de formato e comportamento, não de conhecimento", "O modelo base entende o documento (acerta 74,7% dos campos), mas não segue o formato: só 49% das respostas no schema"],
    ["Há convenções do domínio que um prompt não impõe de forma confiável", "Prestador × tomador, data em ISO, CNPJ só com dígitos, valor líquido, lista fechada de pagamentos"],
    ["É possível obter exemplos rotulados", "O gabarito é gerado antes do documento, então é correto por construção (2.100 exemplos)"],
    ["Os dados são sensíveis e o custo por documento importa", "Dados fiscais de fornecedores; o adaptador roda localmente, sem enviar documentos a terceiros e sem custo por chamada"],
], [W * 0.42, W * 0.58], destaque_col=0))

f.append(KeepTogether([Paragraph("3. Alternativas consideradas", h1), tabela([
    ["Alternativa", "Por que não é a melhor escolha aqui", "Base da conclusão"],
    ["Regras e expressões regulares", "Cada layout novo exige regra nova. Os 4 layouts reservados para o teste quebrariam um extrator por regras feito para os outros 6", "Raciocínio"],
    ["Instrução detalhada no mesmo modelo, sem ajuste", f"Medido: {p(B['documento_exato'])} de documentos corretos, {B['campos_inventados']} campos inventados, todas as respostas com cercas de código e 5 respostas presas em repetição", "Medido"],
    ["Modelo grande via API", "Provavelmente acertaria mais sem ajuste, mas cada documento fiscal sai da empresa e cada chamada tem custo e latência. Não medido neste projeto", "Raciocínio"],
    ["RAG (busca em base de conhecimento)", "Não falta conhecimento ao modelo: falta formato e convenção. Não há o que recuperar", "Raciocínio"],
    ["<b>Fine-tuning QLoRA</b>", f"<b>Ensina formato e convenções com 1.600 exemplos em 26 minutos numa T4 gratuita. Resultado: {p(F['documento_exato'])} de documentos corretos e 1 campo inventado</b>", "<b>Medido</b>"],
], [W * 0.24, W * 0.62, W * 0.14])]))

f.append(CondPageBreak(95 * mm))
f.append(Paragraph("4. A evidência", h1))
f.append(Paragraph(
    "As duas medições usam os mesmos 100 documentos de teste, a mesma instrução, a mesma quantização em 4 bits e a mesma decodificação "
    "determinística. A única diferença é o fine-tuning. Metade dos documentos usa layouts que o treino nunca viu.", body))
f.append(img("g_principal.png", W))
f.append(Spacer(1, 4))
f.append(img("g_campos.png", W))
f.append(Paragraph(
    "O maior salto está na forma de pagamento (de 54% para 100%): o modelo base escrevia \"boleto bancário\" em vez do valor da lista. "
    "O segundo maior está nos nomes: o modelo base trocou prestador e tomador, ou seja, quem cobra e quem paga, em 25 dos 100 documentos.", body))

f.append(CondPageBreak(80 * mm))
f.append(Paragraph("5. O que o ajuste corrigiu", h1))
f.append(tabela([
    ["Falha do modelo base", "Ocorrências (base)", "Depois do ajuste"],
    ["Resposta dentro de cercas de código", "100 de 100", "0: JSON puro"],
    ["Valor como texto, até \"null\" entre aspas", "27 respostas", "0"],
    ["Prestador e tomador trocados (quem cobra × quem paga)", "25 documentos", "0 (restaram 3 nomes truncados)"],
    ["Forma de pagamento fora da lista", "25", "0"],
    ["Número de documento inventado (\"nao fornecido\")", "18", "0"],
    ["Data fora do formato ou errada", "23 campos", "1 campo"],
    ["Resposta presa em repetição até o limite de tokens", "5", "0"],
    ["Valores que não fecham (bruto − retenções ≠ líquido)", "18%", "0%"],
], [W * 0.55, W * 0.22, W * 0.23]))
f.append(Spacer(1, 6))
t = Table([[img("g_perda.png", W * 0.48), Paragraph(
    f"<b>O treino.</b> {C['parametros_treinaveis']:,} parâmetros treináveis".replace(",", ".") + f" (adaptadores LoRA r = {C['lora_r']} nas 7 projeções), "
    f"1 época sobre 1.600 exemplos, perda calculada só sobre o JSON de resposta. A perda de validação acompanha a de treino e se estabiliza "
    f"em {C['perda_validacao_final']:.4f}, sem sinal de sobreajuste dentro dos layouts vistos.<br/><br/>"
    "Os valores tão baixos também dizem algo sobre os dados: os documentos sintéticos são regulares. Por isso o teste com layouts "
    "nunca vistos é a medida que importa, e não a perda.", small)]], colWidths=[W * 0.5, W * 0.5])
t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
f.append(t)

f.append(CondPageBreak(90 * mm))
f.append(Paragraph("6. Onde o fine-tuning não resolveu", h1))
f.append(img("g_layouts.png", W))
f.append(Paragraph(
    "Nos layouts vistos, o modelo ajustado acertou os 50 documentos. Nos 50 de layouts nunca vistos, acertou 74%: generaliza, mas não totalmente. "
    "Dos 14 campos que ele errou, <b>9 são o mesmo erro</b>: no RPS (\"<b>Recibo</b> Provisório de Serviços\"), um layout que o treino nunca viu, "
    "ele classificou o documento como recibo. No treino, a palavra \"RECIBO\" aparecia em 0 das 791 notas fiscais. O modelo aprendeu o "
    "atalho \"RECIBO → recibo\". A causa é uma lacuna do dataset, não da técnica: o teste com layouts novos existe para revelar exatamente isso.", body))
f.append(KeepTogether(tabela([
    ["Limitação", "O que faria a seguir"],
    ["Atalho \"RECIBO → recibo\" (9 de 14 erros)", "Incluir no treino notas fiscais que mencionem \"recibo\" e explicar o RPS na instrução"],
    ["Dados sintéticos, documentos regulares", "Piloto com documentos reais anonimizados, comparando com o lançamento manual"],
    ["Linha de base sem exemplos no prompt (zero-shot)", "Medir uma linha de base few-shot e um modelo grande via API, para dimensionar o ganho com mais precisão"],
    ["100 documentos de teste (1 documento = 1 ponto percentual)", "Rodar o teste completo de 300 documentos numa sessão mais longa"],
], [W * 0.42, W * 0.58])))

f.append(Paragraph("7. Conclusão", h1))
f.append(callout(Paragraph(
    "O fine-tuning foi a escolha correta porque o problema deste domínio é <b>de formato e de convenção, não de conhecimento</b>. "
    f"O modelo base já entendia os documentos, mas não seguia o contrato de saída. O ajuste com QLoRA ensinou esse contrato: o documento "
    f"inteiro correto passou de {p(B['documento_exato'])} para {p(F['documento_exato'])}, as alucinações caíram de {B['campos_inventados']} "
    f"para {F['campos_inventados']}, e tudo isso com um adaptador de 74 MB treinado em 26 minutos numa GPU gratuita, rodando sem enviar dados fiscais "
    "para fora. O resultado em layouts nunca vistos (74%) e o atalho do RPS mostram o limite: o fine-tuning aprende o que os dados mostram, "
    "e a qualidade e a variedade do dataset decidem até onde ele generaliza.", S("cc", fontSize=10.2, leading=14)), fundo=TINT))


doc = BaseDocTemplate("../justificativa_fine_tuning.pt-BR.pdf", pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                      title="Justificativa do fine-tuning — Extração de recibos e NFS-e")
pw, ph = A4
doc.addPageTemplates([
    PageTemplate("capa", [Frame(18 * mm, 16 * mm, pw - 36 * mm, ph - 16 * mm - 100 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=capa),
    PageTemplate("corpo", [Frame(18 * mm, 16 * mm, pw - 36 * mm, ph - 32 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=rodape),
])
doc.build(f)
from pypdf import PdfReader
print("páginas:", len(PdfReader("../justificativa_fine_tuning.pt-BR.pdf").pages))
