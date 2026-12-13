# Sopro

“Eu achei que você não vinha.”

Imagina que seu amigo acabou de aparecer na porta. Agora imagina que ele
apareceu pra buscar as últimas coisas que deixou na sua casa. Dá pra dizer
a mesma frase nas duas situações. O problema é fazer a máquina entender
o que aconteceu do outro lado da porta.

O **Sopro** é um projeto da **Vogal Lab** de síntese de voz em português
brasileiro. Você escreve, escolhe Luma ou Bento e dirige a leitura. Tudo roda
localmente no Mac depois que os pesos são baixados.

[Modelo no Hugging Face](https://huggingface.co/davim0/Sopro-PTBR) ·
[Relatório técnico](paper/sopro.pdf) · [Treino](docs/TRAINING.md) ·
[Resultados por frase](results/) · [Teste de escuta](docs/ESCUTA.md)

## Aperta o play

Estas são leituras sintéticas de “Eu achei que você não vinha.” A pontuação
é exatamente a mesma nos oito arquivos.

| Voz e modelo | Com alegria | Com tristeza |
| --- | --- | --- |
| Luma · Sopro | [Ouvir](examples/luma-sopro-alegre.wav) | [Ouvir](examples/luma-sopro-triste.wav) |
| Bento · Sopro | [Ouvir](examples/bento-sopro-alegre.wav) | [Ouvir](examples/bento-sopro-triste.wav) |
| Luma · Expressivo | [Ouvir](examples/luma-expressivo-alegre.wav) | [Ouvir](examples/luma-expressivo-triste.wav) |
| Bento · Expressivo | [Ouvir](examples/bento-expressivo-alegre.wav) | [Ouvir](examples/bento-expressivo-triste.wav) |

Pra ouvir o Conversa, começa pela [Luma descobrindo que passou](examples/luma-empolgada.wav).
Depois ouve [a mesma voz falando de uma ausência](examples/luma-triste.wav).
Tem também o Bento [tentando acalmar alguém](examples/bento-calma.wav) e
[levando um susto](examples/bento-surpresa.wav).

![Estúdio do Sopro com o Bento lendo uma mensagem em português](docs/preview.png)

## Rodar no Mac

Testado em Apple Silicon, M4 Pro com 24 GB, com [uv](https://docs.astral.sh/uv/)
e Python 3.12. Na primeira execução o uv prepara o ambiente.

```sh
git clone https://github.com/davi-1337/sopro.git
cd sopro
uv run --locked --extra expressivo python -m sopro studio
```

Abra [o estúdio local](http://127.0.0.1:7860), escreva uma mensagem e clique
em **Gerar voz**. O download de cada modelo acontece no primeiro uso.
A saída é um WAV mono, PCM de 16 bits a 24 kHz. O estúdio escuta apenas em
127.0.0.1 e não guarda os textos enviados. Para trabalhar offline com os
arquivos já em cache, defina `HF_HUB_OFFLINE=1`.

| Modo | O que roda | Download de pesos | Limite por pedido |
| --- | --- | ---: | ---: |
| Sopro | Adaptação do Kokoro-82M em ONNX, CPU | 327 MB | 1.800 caracteres |
| Expressivo | Qwen3-TTS 1.7B CustomVoice, MLX 6 bits | ~2,7 GB | 550 caracteres |
| Conversa | VoxCPM2 com duas referências sintéticas, MLX 8 bits | ~3,2 GB | 550 caracteres |

No estúdio com os extras, o Expressivo abre selecionado. Entre os dois modos
maiores, ele teve menos erros de transcrição com os dois reconhecedores usados
aqui. Vale ouvir o Conversa também. Cada motor tem seu próprio par de timbres.
A velocidade entre 0,8 e 1,2 é aproximada nos dois motores maiores.
Em um teste de instalação, a primeira chamada do Expressivo levou cerca
de 31 segundos até salvar uma fala de 2,56 segundos. Os pesos já estavam
em cache e havia outra avaliação rodando no Mac. Essa medição inclui
a carga do modelo e não prevê a latência das chamadas seguintes.

Para usar só o compacto, rode `uv run --locked python -m sopro studio`.
Pelo terminal, o compacto é o padrão.

```sh
uv run --locked python -m sopro say 'Eu achei que você não vinha.' --voice bento --emotion triste --out bento.wav
uv run --locked --extra expressivo python -m sopro say 'A gente conseguiu!' --voice luma --mode expressivo --emotion empolgada --out luma.wav
uv run --locked --extra expressivo python -m sopro say 'Pera aí. Você fez tudo isso hoje?' --voice bento --mode conversa --emotion surpresa --out surpresa.wav
```

As opções de interpretação são `auto`, `natural`, `alegre`, `calma`, `surpresa`,
`triste` e `empolgada`. O modo automático usa um classificador treinado em
192 frases com o MiniLM multilíngue quantizado, baixado à parte. Sem esse
arquivo em modo offline, o sistema usa palavras e fragmentos de palavras.
Para uma fala com subtexto, vale a pena escolher a intenção à mão.

### Fazer três tomadas

O laboratório consegue ler a mesma frase três vezes no Expressivo e escolher
uma tomada. Ele avalia a transcrição com Whisper Small, a duração, o tamanho
das pausas e a variação de altura. Custa mais tempo e baixa o reconhecedor.
Use até 200 caracteres depois da expansão de números. O terminal mostra a
semente e a transcrição de cada candidata.

Em [40 comparações](results/takes.json), a escolha mudou 25 vezes. O Whisper
Small contou 22 edições de palavras na primeira tomada e 11 nas escolhidas.
O [Whisper Turbo](results/takes-changes.json) contou sete em cada condição.
Por isso a seleção só é usada quando você pede.

```sh
uv run --locked --extra lab --extra expressivo python -m lab.takes 'Sabe quem apareceu aqui hoje?' --voice luma --emotion surpresa --out tomada.wav
```

## O que foi treinado

O arquivo [sopro.onnx](https://huggingface.co/davim0/Sopro-PTBR/tree/main)
contém o modelo compacto. Mantivemos congelada a base acústica do
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). Em cima dela treinamos
um controlador residual de **3.682 parâmetros** e fizemos uma busca sobre
misturas de estilos de voz, com 2.856 leituras candidatas.

A ideia foi medir a diferença entre a voz humana e a leitura da mesma frase
pela base. Do [FLEURS](https://huggingface.co/datasets/google/fleurs)
extraímos 2.672 gravações em português brasileiro. Separando as frases antes
do ajuste, ficaram 2.155 gravações para treino, 262 para validação e 255 para
teste interno. A rede recebe oito janelas com 15 atributos cada e prevê
correções de duração e de frequência fundamental. O grafo aplica as duas
antes da geração da onda.

Um detalhe que deu trabalho foi o Bento quase falar igual quando estava
alegre ou triste. Limitar cada emoção separadamente comprimia a diferença
entre as duas. Agora o ajuste preserva a distância entre elas dentro de
um intervalo de altura. Nas [seis frases reservadas](results/holdout-contrast-sopro.json),
a diferença mediana passou de [0,68](results/holdout-independent-sopro.json)
para **3,65 semitons** na voz masculina. Na feminina passou de 3,36 para 3,56.
A taxa de erro de palavras ficou em 2,50% nas duas versões, em 36 leituras
por versão. Esse é um teste de controle de altura. A interpretação depende
também de ritmo, articulação, intensidade e contexto.

Os perfis de emoção ficam em [performance.json](sopro/performance.json).
Usam leituras do Qwen e estatísticas de seis atores do
[emoUERJ](https://doi.org/10.5281/zenodo.5427549). As vozes do Conversa
partem de referências geradas por descrição. Nenhuma gravação humana foi
usada como referência de identidade. Os pesos do [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
e do [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) permanecem originais.

## Como ficou

Em uma sessão aquecida no M4 Pro, o compacto levou **0,175 segundo de
processamento por segundo de áudio**. O pico do processo ficou em 671 MiB.
A [medição](results/final-time.json) exclui download, carga inicial e escrita do WAV.

Lemos [20 frases](bench/prompts.jsonl) com cada voz em interpretação natural,
40 arquivos por sistema. WER mede o erro por palavra. CER mede o erro por
caractere. As duas taxas incluem erros de quem fala e de quem transcreve.

<!-- BENCH_START -->
| Sistema | WER Small | CER Small | WER Turbo | CER Turbo |
| --- | ---: | ---: | ---: | ---: |
| [Kokoro](results/base.json) | 1,91% | 0,25% | 0,42% | 0,10% |
| [Sopro](results/final.json) | 1,69% | 0,35% | 0,42% | 0,10% |
| [Expressivo](results/expressivo.json) | 4,66% | 1,53% | 1,48% | 0,49% |
| [Conversa](results/conversa.json) | 5,30% | 1,68% | 2,54% | 0,74% |

Na [comparação acústica](results/paired.json), os 174 grupos de frase e voz tiveram medidas válidas. O erro médio absoluto do contorno de altura foi de 1,795 semitons na base e 1,674 no Sopro. O erro absoluto do log da duração foi de 0,259 e 0,173, respectivamente. As reduções relativas foram de **6,7%** e **33,2%**. Os [intervalos de 95%](results/paired-interval.json) vieram de 10 mil reamostragens dos 130 textos, mantendo as categorias de voz de cada frase juntas.
<!-- BENCH_END -->

Com o Whisper Small, a diferença entre a base e o compacto veio de uma única
frase sobre geleia de jabuticaba. Ambos tiveram 36 transcrições exatas em 40.
Os [intervalos pareados](results/changes.json) incluem zero.

### Dá pra confundir com uma pessoa?

No [teste exploratório com agentes de IA](docs/ESCUTA.md), o avaliador de cada
modo reconheceu a gravação humana nos 12 pares. Respiração, ruído e finais de
frase deram pistas. Ainda falta uma rodada com ouvintes humanos. Dá pra
participar localmente de dois testes diferentes.

- [Comparar duas sínteses](http://127.0.0.1:7860/ouvir) usa só o estúdio e os exemplos do repositório.
- [Identificar a gravação humana](human/README.md) usa o emoUERJ e guarda as referências fora do Git. Para testar o Conversa, rode os comandos abaixo e abra [a sala de escuta](http://127.0.0.1:7861).

```sh
uv run --locked python -m human.prepare
uv run --locked --extra expressivo python -m human.listen --mode conversa
```

## Reproduzir os experimentos

```sh
uv run --locked --extra lab python -m pytest -q
sh train/reproduce.sh
sh train/expressive.sh
sh bench/interpretation.sh
sh bench/takes.sh
```

O [guia de treino](docs/TRAINING.md) detalha as etapas, o hardware e os
dados. O [protocolo de medição](bench/README.md) descreve os reconhecedores e
a reamostragem por frase. Também estão disponíveis o [levantamento de modelos](docs/models.md),
os [diagnósticos de áudio](quality/README.md) e o [experimento com Chatterbox](lab/CHATTERBOX.md).

O projeto usa a [licença Apache 2.0](LICENSE). Os créditos e os termos das
fontes estão no [NOTICE](NOTICE). Identifique a voz sintética quando alguém
puder confundi-la com uma gravação real. Confira o áudio antes de publicar,
em especial nomes, números e palavras curtas.
