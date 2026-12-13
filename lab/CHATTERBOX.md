# Chatterbox V3 para português brasileiro

Motor experimental de síntese em [MLX](https://github.com/Blaizzy/mlx-audio) no Apple Silicon. A Resemble AI ajustou o [checkpoint de português brasileiro](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br) para a variante local. A seleção do idioma usa `pt`. A variante BR vem dos pesos.

## Como rodar

Abra o terminal na raiz do projeto. Use uma referência **sintética** de 1,5 a 10 segundos em WAV mono de 24 kHz, sem música ou sobreposição. Por exemplo, gere duas referências com o Sopro. A chamada de laboratório aceita um arquivo por vez.

```sh
uv sync --locked --extra expressivo
uv run --locked --extra expressivo python -m sopro say \
  'Hoje eu trouxe um café pra gente tomar na varanda.' \
  --voice luma --emotion natural --out runs/chatter/luma.wav
uv run --locked --extra expressivo python -m sopro say \
  'Era bem cedo quando a gente saiu de casa pra ver o sol nascer.' \
  --voice bento --emotion natural --out runs/chatter/bento.wav
uv run --locked --extra expressivo python -m lab.chatterbox \
  'Como assim, o show já acabou?' --voice luma --emotion surpresa \
  --anchor runs/chatter/luma.wav --seed 703 --out runs/chatter/pergunta.wav
uv run --locked --extra expressivo python -m lab.chatterbox \
  'Finalmente sobrou um pedaço de bolo pra mim!' --voice bento --emotion alegre \
  --anchor runs/chatter/bento.wav --seed 704 --out runs/chatter/resposta.wav
```

A primeira execução do Chatterbox baixa cerca de 3,21 GB de pesos e configurações. Em uma rede lenta, use `HF_HUB_DOWNLOAD_TIMEOUT=360`. Com os arquivos em cache, `HF_HUB_OFFLINE=1` permite confirmar que a geração funciona sem internet. A referência de voz é lida localmente.

Se os arquivos da conversão regional já estiverem em um diretório local, defina `SOPRO_CHATTER_DIR` com o caminho que contém `model.safetensors`, `config.json`, `tokenizer.json` e `Cangjie5_TC.json`. A verificação de integridade é a mesma. O tokenizador de fala S3 continua vindo do cache do Hub.

```python
from lab.chatterbox import render

audio = render(
    text="Quem deixou o guarda-chuva no carro?",
    voice="luma",
    emotion="natural",
    anchor="runs/chatter/luma.wav",
    seed=702,
)
```

A saída é um vetor NumPy mono de ponto flutuante de 32 bits a 24 kHz. O modelo fica em memória entre chamadas do mesmo processo. O nome da voz identifica a faixa escolhida pelo aplicativo. **O timbre vem do WAV.** Trocar apenas o nome entre Luma e Bento mantendo o mesmo WAV preserva o timbre de origem.

As opções `natural`, `calma`, `alegre`, `surpresa`, `triste` e `empolgada` correspondem a ajustes experimentais de intensidade, orientação e temperatura. O modo `auto` usa o classificador do Sopro. A referência também influencia a atuação. Para comparar interpretações, mantenha o texto, a voz e a semente e mude um único controle por vez. A semente permite repetir o experimento na mesma configuração. Outras versões do runtime e do hardware podem mudar o resultado.

## O que muda na conversão

A [conversão MLX](https://huggingface.co/theoracleguy/Chatterbox-Multilingual-pt-br-MLX/blob/7e819419d176166101d76b9bfb2205991bdae062/README.md) documenta distorção em uma etapa do vocoder. No [HiFT original](https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/models/s3gen/hifigan.py), a ativação final usa inclinação 0,01. O MLX Audio 0.6.10 aplica 0,1 nesse ponto. O adaptador do Sopro envolve somente a convolução final da instância com uma segunda LeakyReLU de inclinação 0,1. Valores negativos passam por dois fatores de 0,1, para um efeito de 0,01. Valores positivos permanecem iguais. As ativações intermediárias mantêm o valor original.

O carregador confere a versão de MLX Audio e o hash do método `decode` antes de aplicar o ajuste. Uma implementação diferente requer revisão. Isso evita corrigir duas vezes uma versão futura. O adaptador não modifica bibliotecas instaladas nem carrega scripts remotos. O teste numérico sobre 1.001 valores de −3 a 3 teve diferença absoluta máxima de 3,73 × 10⁻⁹ em relação à ativação direta de inclinação 0,01. Esse valor descreve a operação matemática, sem avaliar a naturalidade da voz.

## Procedência dos pesos

| Componente | Revisão usada | Licença indicada no Hub |
|---|---|---|
| [Conversão regional em precisão original](https://huggingface.co/theoracleguy/Chatterbox-Multilingual-pt-br-MLX/tree/7e819419d176166101d76b9bfb2205991bdae062) | `7e819419d176166101d76b9bfb2205991bdae062` | MIT |
| [Tokenizador de fala S3](https://huggingface.co/mlx-community/S3TokenizerV2/tree/e0c9886f0e1c35ae85b1f27277416fb19fc72bec) | `e0c9886f0e1c35ae85b1f27277416fb19fc72bec` | Ausente nos metadados consultados |

A [lista de fontes do conversor](https://huggingface.co/theoracleguy/Chatterbox-Multilingual-pt-br-MLX/blob/7e819419d176166101d76b9bfb2205991bdae062/conversion.json) identifica os checkpoints de fala, o codificador de voz e os recursos de texto. O laboratório baixa esses dois conjuntos separadamente e verifica por SHA-256 cada arquivo necessário. A licença do Sopro não concede direitos sobre vozes de terceiros. Verifique os termos do tokenizador e das referências antes de qualquer redistribuição.

## Verificação local de funcionamento

O ensaio no Apple M4 Pro de 24 GB usou os áudios sintéticos pf_dora e pm_alex do Kokoro v1.0 lendo “Será que amanhã vai chover de novo?”. As duas referências duram cerca de 2,5 segundos. O modelo leu quatro falas curtas em uma única sessão offline. O [avaliador do projeto](../bench/README.md) reconheceu as 28 palavras após normalizar a pontuação.

| Texto | Referência | Ajuste | Semente | Áudio (s) | Geração (s) |
|---|---|---|---:|---:|---:|
| A janela ficou aberta a noite inteira. | pf_dora | natural | 701 | 2,05 | 8,68 |
| A janela ficou aberta a noite inteira. | pm_alex | natural | 702 | 2,77 | 4,58 |
| Como assim, o show já acabou? | pf_dora | surpresa | 703 | 2,04 | 4,67 |
| Finalmente sobrou um pedaço de bolo pra mim! | pm_alex | alegre | 704 | 2,73 | 5,37 |

O carregamento inicial levou 5,26 s. O pico de alocação reportado pelo MLX foi 3,93 GB. Outros processos de treinamento estavam ativos. Os tempos incluem o condicionamento do timbre. Esse ensaio pequeno mostra que a integração produz fala inteligível e foi mais lenta que a reprodução do áudio nessas condições. Ele não estabelece qualidade de conversação nem superioridade perceptual.

Para medir a correção do HiFT, repetimos a primeira fala com a mesma semente e referência em uma sessão separada. Cada saída bruta tinha 62.400 amostras, capturadas antes de recortar silêncios e ajustar o nível. A fração de amostras com módulo maior ou igual a 0,98 caiu de 6,97% para 0%. O pico absoluto passou de 0,99 para 0,675. Essa diferença diz respeito à saturação de uma fala específica. O impacto perceptual requer escuta.
