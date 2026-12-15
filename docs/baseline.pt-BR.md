# Linha de base: o modelo base, sem fine-tuning

## Como foi medida

| Item | Valor |
|---|---|
| Modelo | `Qwen/Qwen2.5-1.5B-Instruct`, quantizado em 4 bits (NF4), exatamente como no treino |
| Instrução | A mesma do modelo ajustado: os 11 campos, o formato de cada um e a regra do `null` (`INSTRUCAO` no notebook) |
| Decodificação | Gulosa (`do_sample=False`), até 256 tokens novos |
| Documentos | Os 100 do conjunto rápido de teste: 50 de layouts vistos no treino e 50 de layouts nunca vistos |
| Avaliação | `evaluation/avaliar.py` (o notebook usa o mesmo código) |
| Respostas brutas | `results/predicoes_base.jsonl` |
| Tempo | 203 s na T4 |

A única diferença entre esta medição e a do modelo ajustado é o fine-tuning. A instrução, os documentos, a quantização e a decodificação são idênticos.

## Resultado

| Métrica | Base |
|---|---:|
| JSON legível | 95% |
| JSON no formato exigido (11 campos e tipos corretos) | **49%** |
| Acerto por campo | 74,7% |
| **Documento 100% correto** | **14%** |
| Valores coerentes (bruto − retenções = líquido) | 82% |
| Campos inventados (preencheu o que não existe) | 54 |
| Campos errados | 167 |

## Como o modelo base falha

| Falha | Ocorrências | Exemplo real |
|---|---:|---|
| Respostas dentro de cercas de código | 100 de 100 | `` ```json { ... } ``` `` |
| **Troca prestador por tomador** | 25 documentos (26 + 26 campos de nome com erro) | No e-mail "Bom dia, Prisma Comércio ME! … Atenciosamente, Primor Engenharia", o modelo pôs a Prisma, que paga, como prestadora |
| Número como texto, até `null` entre aspas | 27 + 27 respostas | `"valor_servicos": "29381.18"`, `"valor_liquido": "null"` |
| Forma de pagamento fora da lista | 25 | `"boleto bancário"` em vez de `"boleto"` |
| Inventa número do documento | 18 | `"numero": "nao fornecido"`, `"numero": "RECIBO 24847"` |
| Inventa forma de pagamento | 17 | Preenche quando o documento não diz |
| Data fora do formato | 13 | `"25/02/25"` em vez de `"2025-02-27"` (e errou o dia) |
| Repetição sem fim | 5 | `"numero": "RECB000000000…"` até o limite de tokens |

### Exemplo completo (`tv-00024`, mensagem de WhatsApp)

**Documento**
```
oi, tudo certo? mensagem para Ponto Certo Comércio Soluções ME
passando o recibo do serviço (projeto estrutural de residência unifamiliar)
data: 27/02/25
valor 29.381,18 reais
pagamento: cartão de crédito
Horizonte Engenharia S.A. - cnpj 05664196000132
```

**Modelo base**
```json
{ "tipo_documento": "recibo", "numero": "nao fornecido", "data_emissao": "25/02/25",
  "prestador_nome": "Horizonte Engenharia S.A.", "prestador_cnpj": "05664196000132",
  "tomador_nome": "Ponto Certo Comércio Soluções ME",
  "descricao_servico": "projeto estrutural de residência unifamiliar",
  "valor_servicos": "29381.18", "retencoes": null, "valor_liquido": "null", "forma_pagamento": "cartao"
```
O modelo base comete quatro erros nesse exemplo:
- inventou o número do documento;
- errou o dia e o formato da data;
- devolveu os valores como texto, com `"null"` no lugar do valor líquido;
- não fechou o JSON.

**Modelo ajustado**
```json
{"tipo_documento": "recibo", "numero": null, "data_emissao": "2025-02-27", "prestador_nome": "Horizonte Engenharia S.A.",
 "prestador_cnpj": "05664196000132", "tomador_nome": "Ponto Certo Comércio Soluções ME",
 "descricao_servico": "Projeto estrutural de residência unifamiliar", "valor_servicos": 29381.18,
 "retencoes": null, "valor_liquido": 29381.18, "forma_pagamento": "cartao"}
```
Idêntico ao gabarito.

## O que a linha de base mostra

O modelo base **entende** o documento: acerta a maioria dos valores e dos nomes quando consegue responder. O que ele não tem é a **disciplina do formato** (tipos, lista fechada, `null` de verdade, JSON sem enfeite) nem as **convenções do domínio** (quem é prestador e quem é tomador, data em ISO, valor líquido). A instrução detalhada, com os 11 campos e as regras, não foi suficiente para impor essas convenções. Ensiná-las é o papel do fine-tuning, e esse é o argumento central do [PDF de justificativa](justificativa_fine_tuning.pt-BR.pdf). A linha de base usou instrução sem exemplos (zero-shot); um prompt com exemplos (few-shot) não foi testado e pode reduzir parte da diferença (veja as limitações no [README](../README.pt-BR.md#limitações-e-próximos-passos)).
