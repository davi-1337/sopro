# Avaliação local de fala em português brasileiro

As 32 frases em [prompts.jsonl](prompts.jsonl) foram escritas para este projeto.
Há 12 para ajuste (`dev`) e 20 para avaliação (`test`). Incluem perguntas,
diálogo, instruções, interjeições e leituras com pausas. São frases curtas
e não cobrem leitura longa, nomes raros ou normalização de dígitos.
Use só `dev` para escolher os parâmetros. Fixe o modelo antes de medir `test`.

## Rodar

Instale o grupo `lab` no Apple Silicon. Cada diretório de avaliação deve
conter as duas vozes, cada uma com um WAV mono a 24 kHz por frase.
Por exemplo, para a primeira frase de teste, forneça
`runs/final/luma/test01.wav` e `runs/final/bento/test01.wav`.
A avaliação falha se faltar algum dos arquivos esperados.

```sh
uv run --extra lab python -m bench.score runs/final --split test --out runs/report.json
uv run --extra lab python -m unittest bench.test_score
```

O relatório inclui cada transcrição, o texto de referência, os valores por
arquivo e as agregações de cada voz e do conjunto. Os testes unitários usam
uma transcrição simulada e dispensam os pesos.

Em Python, passe um caminho ou um vetor mono de PCM inteiro ou ponto flutuante
com escala nominal de −1 a 1.

```python
from bench.score import load_prompts, score_audio

row = load_prompts("dev")[0]
result = score_audio(f"runs/trial/luma/{row['id']}.wav", row["text"])
print(result["transcript"], result["wer"], result["cer"])
```

## Como interpretar

A primeira execução baixa o [Whisper Small multilíngue para MLX](https://huggingface.co/mlx-community/whisper-small-mlx/tree/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e).
Após baixar os arquivos, defina `HF_HUB_OFFLINE=1` para avaliar sem rede.
O áudio é reamostrado de 24 para 16 kHz com `scipy.signal.resample_poly`.
O reconhecedor recebe cada arquivo isoladamente, com idioma português,
temperatura zero e sem o texto de referência.

- **WER e CER** medem a distância de Levenshtein em palavras e caracteres,
  respectivamente. As taxas são frações. Os totais dividem a soma das edições
  pela soma dos comprimentos das referências. Inserções podem levar a taxas
  acima de um. As duas medidas usam Unicode NFC, ignoram maiúsculas e
  substituem pontuação por espaços. Os acentos são preservados.
  O CER também ignora espaços. `exact` conta transcrições com WER zero.
- **Sinal** usa os dados originais a 24 kHz. `peak` é o pico absoluto.
  `clip_fraction` mede a fração de amostras com amplitude absoluta de pelo
  menos 0,999. Isso sinaliza possível saturação. `near_clip_utterances`
  conta arquivos com pelo menos uma dessas amostras. `rms_dbfs` tem piso
  de −120 dBFS. `silence_fraction` mede o tempo em janelas consecutivas
  de 20 ms com RMS abaixo de −45 dBFS, incluindo a última janela parcial.
  As médias de silêncio e RMS dão peso igual a cada arquivo.

Essas taxas refletem erros da síntese **e** do reconhecedor. Por exemplo,
“conserto” e “concerto” soam iguais em muitos sotaques. Uma transcrição exata
também pode vir de uma voz monótona. Para avaliar naturalidade, compare
amostras às cegas com volume semelhante e ordem aleatória, registrando a
preferência dos ouvintes à parte. Compare tempos de síntese sem incluir
o reconhecimento.

## Comparação pareada

```sh
uv run python -m bench.compare runs/base.json runs/report.json --out runs/delta.json
```

As duas entradas devem vir de `bench.score`, com o mesmo conjunto e reconhecedor.
`delta` é a taxa da segunda versão menos a da primeira, em frações.
Um valor de −0,01 significa redução de um ponto percentual. Cada uma das
dez mil reamostragens sorteia frases com reposição, sempre mantendo as duas
vozes e as duas versões da mesma frase juntas. O resultado traz os percentis
2,5 e 97,5 das diferenças nas taxas agregadas, com semente 2026. A faixa
descreve a variação ao trocar as frases dentro deste conjunto pequeno.
Ela não mede variação entre ouvintes, outros locutores ou treinamentos.
