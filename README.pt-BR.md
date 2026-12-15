# Fine-tuning de um LLM de 1,5 bilhão de parâmetros com QLoRA para extrair recibos e notas fiscais de serviço em JSON

[English](README.md) · **Português**

[![Modelo no Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Modelo-qlora--invoice--extraction--ptbr-yellow)](https://huggingface.co/SamuelSousa/qlora-invoice-extraction-ptbr) [![Dataset no Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-2.1k%20documentos-yellow)](https://huggingface.co/datasets/SamuelSousa/qlora-invoice-extraction-ptbr) [![Licença: MIT](https://img.shields.io/badge/Licen%C3%A7a-MIT-blue.svg)](LICENSE)

Um modelo aberto pequeno (`Qwen2.5-1.5B-Instruct`), ajustado com **QLoRA no Google Colab gratuito (T4) em 26 minutos**, transforma notas fiscais de serviço (NFS-e) e recibos escritos em texto livre num registro JSON com 11 campos fixos. **O documento inteiro correto sobe de 14% para 87%**, e os campos inventados caem de 54 para 1.

![Resultados: modelo base × ajustado](docs/img/g_principal.png)

| Métrica (100 documentos de teste) | Modelo base | **Ajustado (QLoRA)** |
|---|---:|---:|
| **Documento 100% correto (os 11 campos)** | 14% | **87%** |
| Documento 100% correto, layouts vistos no treino | 8% | **100%** |
| Documento 100% correto, **layouts nunca vistos** | 20% | **74%** |
| Resposta no schema JSON | 49% | **99%** |
| Acerto por campo | 74,7% | **98,7%** |
| Campos inventados (valor onde a resposta é `null`) | 54 | **1** |
| Bruto − retenções = líquido | 82% | **100%** |

As duas medições usam a mesma instrução, o mesmo modelo quantizado em 4 bits, a mesma decodificação gulosa e os mesmos documentos. **A única diferença é o fine-tuning.**

## Principal achado: o problema era de formato, não de conhecimento

O modelo base já *entendia* os documentos: acertava cerca de 75% dos campos isolados. O que faltava era o **contrato de saída e as convenções do domínio**, e uma instrução detalhada sozinha não os impôs:

- colocou as 100 respostas dentro de cercas de código Markdown;
- devolveu números como texto, inclusive a string `"null"`;
- escreveu `"boleto bancário"` em vez do valor permitido `"boleto"`;
- **trocou prestador e tomador em 25 dos 100 documentos**, o que inverte o sentido do pagamento no lançamento contábil;
- em 5 documentos, entrou em repetição até o limite de tokens.

Ensinar a um modelo um formato fixo e um conjunto de convenções, em escala, é exatamente o papel do fine-tuning. RAG não ajudaria, porque não falta conhecimento ao modelo.

A [linha de base completa](docs/baseline.pt-BR.md) mostra respostas reais do modelo base. A [justificativa técnica em PDF](docs/justificativa_fine_tuning.pt-BR.pdf) compara o fine-tuning com regras, prompt, modelo grande via API e RAG.

## Por que esta avaliação é confiável

- **Gabarito correto por construção.** O gerador sorteia primeiro o registro estruturado e só depois escreve o documento a partir dele.
- **Verificação de derivabilidade.** Todo campo preenchido no gabarito precisa estar no texto, senão o gerador falha. Isso pegou defeitos nos modelos de documento antes do treino.
- **Layouts reservados.** 4 dos 10 layouts aparecem **somente** no teste:
  - tabela;
  - RPS de prefeitura antiga;
  - declaração de autônomo;
  - fatura bilíngue.

  É assim que se separa "aprendeu a extrair" de "decorou o molde".
- **Linha de base justa.** A mesma instrução, quantização, decodificação e documentos da execução ajustada.
- **Pontuação rigorosa.** Uma resposta sem JSON legível leva zero em todos os campos. O próprio avaliador foi testado com predições perfeitas, com falhas típicas e vazias antes de ser usado.
- **Reprodutível.** Sementes fixas. Rodar a avaliação de novo fora do Colab reproduz os números exatamente.

## O erro que restou, e por que ele é útil

Dos 14 erros de campo do modelo ajustado, 9 são o mesmo: no layout reservado **"RPS – *Recibo* Provisório de Serviços"**, ele classifica a nota como `recibo`. No treino, a palavra *"RECIBO"* aparecia em **0 das 791** notas fiscais, e o modelo aprendeu o atalho *"RECIBO" → recibo*. A falha é uma lacuna do dataset, não da técnica, e os layouts reservados existem para revelar exatamente esse tipo de atalho.

## Como funciona

**Tarefa.** Documento em texto livre → JSON com 11 campos (`tipo_documento`, `numero`, `data_emissao`, `prestador_nome`, `prestador_cnpj`, `tomador_nome`, `descricao_servico`, `valor_servicos`, `retencoes`, `valor_liquido`, `forma_pagamento`). Campo ausente no documento = `null`.

**Dataset** (`data/*.parquet`, sintético, com nomes fictícios e CNPJs válidos no formato)

| Conjunto | Documentos | Layouts |
|---|---:|---|
| Treino | 1.600 | 6 |
| Validação | 200 | os mesmos 6 |
| Teste | 300 | 6 vistos + 4 reservados |
| Teste rápido, usado no Colab | 100 | 50 de layouts vistos, 50 de layouts reservados |

A variação cobre o que existe em documentos reais:
- 6 formatos de data e 5 de valor;
- CNPJ com e sem máscara;
- ruído de OCR;
- campos ausentes.

**Treino**

| Item | Valor |
|---|---|
| Modelo base | `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0) |
| Quantização | 4 bits NF4, dupla quantização, cálculo em fp16 |
| LoRA | r = 16, α = 32, dropout 0,05, nas 7 projeções (atenção + MLP) |
| Parâmetros treináveis | 18,5 milhões (cerca de 1,2% do modelo) |
| Otimização | 1 época, lr 2e-4 com cosseno, lote efetivo 16, `paged_adamw_8bit`, gradient checkpointing |
| Máscara de perda | Perda só sobre o JSON de resposta |
| Hardware e tempo | Colab gratuito, Tesla T4, 26 min |
| Tamanho do adaptador | 74 MB |

## Usar o adaptador treinado

O adaptador LoRA está publicado no Hugging Face Hub: **[SamuelSousa/qlora-invoice-extraction-ptbr](https://huggingface.co/SamuelSousa/qlora-invoice-extraction-ptbr)**. A página do modelo tem um exemplo completo de uso, com a instrução exata usada no treino. O dataset também está no Hub: [SamuelSousa/qlora-invoice-extraction-ptbr](https://huggingface.co/datasets/SamuelSousa/qlora-invoice-extraction-ptbr).

## Como reproduzir

**Treinar e avaliar (Google Colab, cerca de 45 min):**
1. Envie `notebooks/finetuning_qlora_extracao.ipynb` ao Colab.
2. Escolha *Ambiente de execução → T4 GPU* e depois *Executar tudo*.
3. Quando ele pedir, envie os 3 arquivos de `data/`.
4. A última célula baixa o `results.zip`.

**Regenerar os dados e reavaliar (sem GPU):**
```bash
pip install pandas pyarrow
python generator/gerar_dataset.py
python evaluation/avaliar.py --predicoes results/predicoes_base.jsonl results/predicoes_finetuned.jsonl
```

## Estrutura

```
data/           treino, validação e teste (.parquet)
generator/      gerador sintético com verificação de derivabilidade
notebooks/      notebook do Colab: linha de base → treino QLoRA → avaliação
evaluation/     script de avaliação: 9 métricas, por campo e por layout
results/        predições (base e ajustado), métricas, curva de perda, configuração
docs/           linha de base, justificativa técnica (PDF) e gráficos
```

## Limitações e próximos passos

| Limitação | Próximo passo |
|---|---|
| Atalho "RECIBO → recibo" no layout RPS | Incluir no treino notas fiscais que mencionem "recibo" e definir o RPS na instrução |
| Documentos sintéticos e regulares (perda de validação 0,003) | Piloto com documentos reais anonimizados |
| 74% em layouts nunca vistos | Mais variedade de layouts no treino |
| Linha de base apenas zero-shot | Medir uma linha de base few-shot e um modelo grande via API |
| Teste rápido de 100 documentos | Rodar o teste completo de 300 |

## Licença

[MIT](LICENSE). Dataset sintético: todos os nomes e CNPJs são fictícios.
