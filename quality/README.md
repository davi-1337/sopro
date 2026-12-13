# Diagnóstico de qualidade e expressividade

Este pacote roda em CPU e guarda um relatório em JSON. A pergunta de naturalidade
fica com os ouvintes do [teste cego](../listening/README.md). As medições abaixo
ajudam a isolar três problemas diferentes. Uma voz pode ser limpa, variar pouco
de timbre e ainda ter uma entonação que soa mecânica.

## Rodar a partir da raiz do Sopro

Use o ambiente de laboratório do projeto. É preciso ter `curl` no PATH.
O primeiro comando lê WAVs mono com pelo menos 0,5 segundo a partir de 16 kHz.
As vozes são agrupadas por pasta `luma/` e `bento/` ou pelo prefixo do arquivo
`luma-`, `luma_`, `bento-` e `bento_`. Outros nomes entram em `ungrouped`, sem
comparação de timbre. Inclua uma só pessoa sintética por grupo.

```sh
uv run --extra lab python -m quality runs/final --out runs/quality/final.json
uv run --extra lab python -m quality runs/base --out runs/quality/base.json
uv run --extra lab python -m pytest -q quality
```

A primeira execução baixa dois arquivos ONNX públicos, aproximadamente 28 MB no
total, confere o SHA-256 e guarda os arquivos em `runs/quality/`. Os modelos
são executados localmente com ONNX Runtime. A ferramenta não envia o áudio e não
salva os vetores de voz. A opção `--acoustic-only` pula os dois modelos e os
downloads. O conjunto de testes funciona sem rede, incluindo um teste de integração
condicional à presença dos pesos.

## O que observar

| Campo | Interpretação |
| --- | --- |
| `dns_sig`, `dns_bak`, `dns_ovrl` | Estimativas relativas à qualidade da fala, do fundo e do conjunto. A aplicação original é supressão de ruído. |
| `speaker_cosine` | Média do cosseno entre o vetor de um arquivo e o de cada outro arquivo da mesma voz. Só aparece a partir de dois arquivos. |
| `cross_voice_cosine` | Média de todos os cossenos entre duas vozes. Serve de contraste à consistência interna. |
| `f0_median_hz`, `f0_span_st` | Mediana de F0 em Hz e distância entre os percentis 10 e 90 em semitons. |
| `f0_end_shift_st` | Diferença entre as medianas dos últimos e dos primeiros 20% dos quadros sonoros. Mostra se a fala sobe ou desce no fim. |
| `f0_local_motion_st` | Mediana da mudança absoluta de F0 em 50 ms dentro de trechos sonoros contínuos. |
| `voiced_fraction` | Proporção de quadros com F0 detectada. As medidas insuficientes de F0 ficam nulas e entram no contador de falhas. |
| `loudness_span_db` | Distância p90 − p10 da potência em dB entre quadros ativos de 10 ms. Esta medida não segue a norma LUFS. |
| `pause_fraction`, `max_pause_ms` | Proporção e maior duração de pausas internas de pelo menos 120 ms. Quadro ativo se a potência fica até 32 dB abaixo do p95 do arquivo. |
| `clip_fraction` | Proporção de amostras acima de 0,999 em módulo ou iguais ao limite. |

Leia cada medida junto com a duração de áudio e a condição de gravação. O DNSMOS
P.835 usa intervalos de 9,01 segundos em passos de um segundo. Seguindo o cálculo
da Microsoft, os arquivos curtos são duplicados até caber um intervalo. O JSON
sinaliza o procedimento em `dns_repeated` e inclui `dns_windows`. Esse efeito é
importante em frases curtas. A entrada dos dois modelos é reamostrada para
16 kHz com filtro polifásico. O cálculo acústico principal usa o WAV original.
A faixa do rastreador de F0 do Praat vai de 70 a 450 Hz com passo de 10 ms.

O codificador de timbre foi treinado em VoxCeleb. O texto, o microfone, a
emoção, a duração da frase e até o silêncio afetam o cosseno. Uma voz muito
monótona pode parecer excepcionalmente estável. Compare o mesmo conjunto de
frases por voz, e mantenha a emoção e os comprimentos comparáveis. Não use um
limiar universal de aprovação. A palavra *consistência* aqui se aplica às
tomadas sintéticas de uma voz do Sopro. O relatório de referência humana
dispensa o codificador de voz.

## Comparação com gravações

Prepare o corpus seguindo as instruções em [human](../human/). Para consultar
a fala neutra dos atores de calibração, rode o comando abaixo com leituras
também neutras em `runs/final/`. O filtro `--emotion` se aplica somente às
linhas dos manifestos JSONL. Uma pasta de WAVs sempre entra por inteiro.

```sh
uv run --extra lab python -m quality runs/final \
  --reference human/private/manifest.jsonl --split calibration --emotion natural \
  --out runs/quality/neutral.json
```

Também é possível passar outra árvore de WAVs em `--reference`. Cada grupo da
pasta principal precisa ter um correspondente na referência. O relatório calcula
a distância de Wasserstein unidimensional (`w1`) de cada característica em
sua unidade original, sem misturar as escalas. Uma distância menor indica
distribuições marginais mais próximas naquela medida. A proximidade não informa
se a intenção da frase foi transmitida. Os grupos humanos podem ter vários
atores diferentes. Só entram linhas aceitas pelo processo de preparação quando
existe o campo `accepted`.

## Experimento exploratório de emoção

```sh
uv run --extra lab python -m quality.emotion \
  --out runs/quality/emotion.json --weights runs/quality/probe.npz
```

Esse experimento reconhece rótulos de atuação no áudio de calibração. Ele é
independente do seletor de emoção por texto do estúdio. O mesmo script restringe
os IDs a `m01–m03` e `w01–w03` mesmo se o manifesto mudar. Usa quatro classes
do emoUERJ, na ordem natural, alegre, triste e raiva. O modelo ajusta por mínimos
quadrados regularizados uma saída para cada classe. Há ponderação inversa pela
frequência de classe, padronização só no treino e penalidade de 0,25 multiplicada
pelo tamanho do treino. As 14 medidas acústicas incluem movimento de F0,
distribuição de energia, pausas, periodicidade e equilíbrio espectral. As bandas
e agregações são próprias desta implementação, inspiradas na literatura de
[GeMAPS](https://doi.org/10.1109/TAFFC.2015.2457417).

O resultado principal, `signal_ok_actor_out`, só exige que o áudio passe no filtro físico de sinal e tenha medidas válidas. Cada ator fica de fora em uma rodada. Falas mais expressivas podem ter transcrição difícil, sobretudo com choro. Para quantificar o efeito do texto, as três análises adicionais abaixo usam o mesmo subconjunto com transcrição aceita.

1. `phrase_only` prevê a emoção majoritária da mesma frase em outros atores. É
   um controle do viés de escolha das frases no corpus. Empates usam a ordem
   declarada das classes.
2. `actor_out` exclui do ajuste o ator avaliado. Cada exemplo aparece uma vez
   na avaliação. A mesma frase pode ocorrer no treino com outro ator.
3. `actor_and_phrase_out` exclui do treino tanto aquele ator quanto aquela
   frase, inclusive nas gravações de outros atores.

A matriz de confusão tem rótulos de referência nas linhas e previsões nas
colunas. `macro_recall` é a média de acertos por classe presente. O modelo
opcional de saída é reajustado em todos os exemplos de calibração com sinal e medidas válidas. O protocolo
tem poucos atores e frases. A atuação de quatro emoções em estúdio é um
domínio diferente da fala espontânea e da síntese em seis estilos. Este
experimento não valida a emoção das vozes sintéticas.

## Fontes e limites

- Microsoft, [DNSMOS P.835](https://arxiv.org/abs/2110.01763), [implementação e calibração](https://github.com/microsoft/DNS-Challenge/blob/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/dnsmos_local.py) e [licença do repositório](https://github.com/microsoft/DNS-Challenge/blob/785ab12275d5cf9341c5e946b0eee9f8825ece3b/LICENSE). O modelo mede degradações do sinal. Os números não equivalem a avaliações de naturalidade por brasileiros.
- WeSpeaker, [VoxCeleb ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e), CC BY 4.0. A [referência de inferência](https://github.com/wenet-e2e/wespeaker/blob/master/wespeaker/bin/infer_onnx.py) usa 80 bandas, Hamming de 25 ms, avanço de 10 ms, sem dither e com subtração da média por banda. A implementação NumPy acompanha [Kaldi fbank](https://docs.pytorch.org/audio/stable/generated/torchaudio.compliance.kaldi.fbank.html).
- Bastos Germano, Tcheou, Henriques e Gomes Junior. [emoUERJ, 2021](https://doi.org/10.5281/zenodo.5427549), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). O experimento extrai estatísticas de gravações preparadas localmente, sem redistribuir os áudios.
- O [Open TTS Leaderboard](https://github.com/huggingface/open-tts-leaderboard) restringe UTMOS22 ao inglês. Os estudos [TTSDS2](https://arxiv.org/abs/2506.19441) e [Beyond Naturalness](https://arxiv.org/abs/2608.09930) discutem as dificuldades de transformar uma única previsão automática em evidência sobre a percepção de linguagem e naturalidade.

## Conferência opcional da implementação

O utilitário abaixo compara os vetores de características e de timbre com uma
segunda implementação. A mesma rotina acrescenta ruído branco ao sinal, com
relação sinal-ruído esperada de 10 dB, para verificar a direção da mudança no
indicador de ruído de fundo. O áudio modificado existe só em memória.
O pacote adicional fica isolado na pasta de experimentos.

```sh
uv sync --extra lab
uv pip install --python .venv/bin/python --no-deps --target runs/quality/torch-check torchaudio==2.11.1
PYTHONPATH=runs/quality/torch-check .venv/bin/python -m quality.parity runs/final
```

### O que os dados de calibração mostram

No [relatório reproduzível](calibration.json) há seis atores de calibração e
dez famílias de frases. A medida principal é a média da taxa de acerto das
quatro classes, de modo que o grupo com mais exemplos não domine o resultado.
Um sorteio uniforme tem expectativa de 25%.

| Condição | Gravações | Acerto total | Média por classe |
| --- | ---: | ---: | ---: |
| Áudio válido, ator excluído | 265 | 64,53% | 64,76% |
| Transcrição aceita, só frase | 203 | 37,93% | 35,02% |
| Transcrição aceita, ator excluído | 203 | 58,13% | 62,12% |
| Transcrição aceita, ator e frase excluídos | 203 | 46,31% | 51,55% |

A exigência de transcrição aceita reduziu as falas tristes de 63 para 31,
enquanto as de raiva passaram de 68 para 61. Por isso a comparação com o
controle de frase usa só as três últimas linhas. Quando a frase também fica
de fora, a média por classe cai 10,57 pontos percentuais. Nessa condição,
29 das 52 leituras neutras foram classificadas como tristes. Isso limita o
uso do classificador para escolher vozes ou inferir a emoção de uma fala
individual. Os atores reservados para teste não entram nesta tabela.
