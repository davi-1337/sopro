# Como treinar o Sopro

Use um checkout limpo no Apple Silicon com Python 3.12, uv e alguns GB livres.
A síntese depende do ONNX Runtime em CPU. O laboratório usa MLX para o treino
do controlador e as transcrições. A interface de inferência dispensa o laboratório.

```sh
sh train/reproduce.sh
```

O script baixa os artefatos públicos e executa as etapas abaixo. As buscas
mantêm arquivos de retomada em `runs/`. Inicie em outro checkout para trocar
os dados, a semente ou as regras de pontuação sem misturar resultados.
A exportação escreve `artifacts/sopro.onnx`. Um treino novo pode produzir
outro hash. Para carregá-lo explicitamente, use
`uv run --extra lab python -m sopro --model artifacts/sopro.onnx studio`.

## Ordem dos experimentos

1. `python -m train.assets --fleurs` baixa a conversão v1.0 do Kokoro, os vetores
   de estilo e o treino PT-BR do [FLEURS](https://huggingface.co/datasets/google/fleurs).
   As fontes e os créditos estão no [NOTICE](../NOTICE). O próprio Hub fixa
   a revisão do corpus. Os pesos acústicos permanecem congelados.
2. `python -m train.style` procura duas combinações convexas por voz. Cada uma
   mistura quatro estilos, separando os 128 canais de timbre dos 128 canais
   de prosódia. A busca usa a fonemização original da base. Os 20 candidatos
   iniciais leem as mesmas 12 frases. As melhores cinco combinações geram
   dez descendentes. A segunda rodada tem 15 candidatos e 36 novas frases.
   As melhores quatro geram mais cinco. A última rodada tem nove candidatos
   e 72 frases. Cada candidato de uma rodada lê o mesmo material. Os textos
   estão em [utterances.jsonl](../train/utterances.jsonl). A perda inclui
   0,62 CER + 0,38 WER, penalidades fracas de frequência fundamental e
   silêncio e uma penalidade por saturação. O reconhecedor é Whisper Small.
   Os limiares são heurísticos. A perda não mede preferência humana.
3. `python -m train.pairs` sintetiza cada combinação de frase e categoria
   de voz do FLEURS com o Kokoro original. Mede a região entre o primeiro
   e o último quadro sonoro e a mediana de F0 em oito janelas iguais.
   Os arquivos de trabalho guardam estatísticas, sem incluir gravações.
4. `python -m train.contour` extrai os mesmos alvos da fala humana com Praat
   e ajusta uma rede de duas saídas à diferença entre a gravação e a síntese.
   As leituras da mesma frase permanecem juntas. O último dígito do ID
   separa teste (0), desenvolvimento (1) e treino (2 a 9). A rede recebe
   oito janelas de 15 atributos cada, projeta em 32 canais, concatena a
   vizinhança temporal e soma um bloco residual com tanh. Uma cabeça gera
   oito deslocamentos de F0 centrados, a outra estima a diferença de log
   da duração. A perda pseudo-Huber usa escalas de três semitons e 0,2
   unidade logarítmica. AdamW, lote 64, taxa 0,002, máximo de 100 épocas,
   parada após 12 épocas sem melhora na validação. A medição na saída da
   rede é uma estimativa. A avaliação do áudio renderizado é separada.
5. `python -m train.select` escolhe um dos três bancos finalistas por voz
   nas 12 frases de desenvolvimento. Testa forças de 0, 0,35, 0,7 e 1.
   A calibração usa até 75 gravações de desenvolvimento por voz e minimiza
   a soma do erro de log da duração, 0,1 vez o erro em semitons e 0,5 vez a
   perda nas 12 frases. A força zero permite desligar a correção se a base
   funcionar melhor. O grafo ONNX incorpora os bancos, a rede, a interpolação
   do contorno antes do vocoder e o multiplicador de velocidade antes do
   arredondamento das durações. O aplicativo fonemiza e prepara as janelas.
6. `sh bench/evaluate.sh` compara a base e a exportação no conjunto reservado.
   O relatório inclui dois reconhecedores relacionados da família Whisper,
   intervalos por reamostragem de frases e erros acústicos nas leituras
   reservadas do FLEURS. Leia também [o protocolo](../bench/README.md).

A comparação usa o mesmo tratamento de números, fonemas e pausas para as
duas condições. A base usa pf_dora e pm_alex. As 120 frases de busca, as 12
de desenvolvimento e as 20 de avaliação são distintas. O FLEURS é um corpus
de leitura. Este protocolo não mede conversa espontânea ou preferência de ouvintes.

## Interpretação e emoção

`sh train/expressive.sh` reproduz a parte expressiva. Este caminho baixa ainda
dois modelos MLX, o codificador de texto e o emoUERJ. O treino do grafo compacto
não depende desses downloads. Para repetir a calibração de tom, rode também a
parte expressiva. O repositório já inclui os perfis necessários para inferência.

* Em [affect.jsonl](../train/affect.jsonl) há seis rótulos de intenção, com
  32 exemplos de ajuste e oito de desenvolvimento por classe. Comparamos
  n-gramas a uma regressão ridge em embeddings multilíngues. A segunda
  opção é usada por padrão em modo automático. Na ausência do encoder em
  modo offline, a opção lexical continua disponível.
* O Qwen3-TTS lê oito frases de seis maneiras com dois timbres, em 96 tomadas.
  A comparação com a versão neutra de cada frase produz uma curva por
  interpretação. Para alegria e tristeza usamos também a diferença de F0
  mediana em relação à fala neutra por ator de calibração do emoUERJ.
  Limitamos a influência de interpretações extremas. Essa curva entra no
  grafo do Sopro antes da geração da forma de onda. O banco de voz permanece
  fixo enquanto a curva muda.
* A direção da fala expressiva é um experimento separado. Para cada uma das
  192 frases de treino, geramos três leituras por voz com instruções e
  temperaturas diferentes. A regressão estima o custo de cada opção a
  partir da emoção, da pontuação e do comprimento. O custo combina erros
  de transcrição, distância de medidas de F0, duração e pausas. As seis
  partições de validação mantêm todas as tomadas da mesma frase juntas.
  Se a política contextual perder para uma escolha constante, guardamos
  a constante. Os resultados são aproximações instrumentais.
* Em Conversa, as referências artificiais em `sopro/anchors` vieram de
  descrições de voz e sementes fixas. São entradas do VoxCPM2. O diretório
  `runs/anchors` recebe novas amostras durante a reprodução. Os exemplos
  distribuídos ficam separados para que o teste use sempre as mesmas vozes.

Os pesos de Qwen3-TTS e VoxCPM2 permanecem inalterados. As políticas,
o grafo modificado e os controles prosódicos do Sopro são os artefatos
deste projeto. O [levantamento de modelos](models.md) e o [experimento de
vocoder](../lab/CHATTERBOX.md) detalham as opções avaliadas.

## A frase é a mesma. A intenção muda.

No primeiro ajuste, limitar cada deslocamento de registro separadamente quase
apagou a diferença entre alegria e tristeza do Bento. Os dois registros
masculinos medidos no emoUERJ estavam acima do neutro. A versão publicada
separa o ponto médio do par e a distância entre as duas emoções. Em semitons,
sejam H os deslocamentos humanos por ator agregados pela mediana e T as médias
das curvas de controle derivadas do Qwen. Os índices a e t indicam alegre e triste.

```text
d = 0,7 × clip(Ha − Ht, ±5) + 0,3 × (Ta − Tt)
h = clip(d / 2, ±2)
m = clip(0,7 × média(H) + 0,3 × média(T), ±(2,25 − |h|))
alegre = clip(curva_a − Ta + m + h, ±2,5)
triste = clip(curva_t − Tt + m − h, ±2,5)
```

O grafo limita a soma desse perfil externo e da correção residual a ±3 semitons.
Os limites são escolhas de engenharia. Nessa fonte, frases e emoções se
confundem e há apenas três atores de calibração por categoria. As medidas de
F0 não avaliam a capacidade de comunicar uma emoção a ouvintes.

Depois das duas receitas de treino, rode os diagnósticos na raiz.

```sh
sh bench/interpretation.sh
sh bench/takes.sh
```

O primeiro compara a calibração independente e a conjunta nas seis frases de
desenvolvimento e nas seis reservadas de [contrast.py](../bench/contrast.py).
Cada conjunto gera 36 leituras por versão. Usamos a mediana das seis diferenças
pareadas de F0 mediana em semitons, separadamente por voz. A interpretação
natural permite verificar também o centro da voz. As opções maiores participam
apenas do diagnóstico de desenvolvimento. O Qwen recebe a mesma semente por
texto. No Conversa, a semente inclui a emoção, como na aplicação. Use uma
pasta de trabalho limpa ao alterar o protocolo, pois os WAVs são reutilizados.

O segundo compara uma leitura com a seleção de uma entre três em Expressivo.
Mantemos o texto, o timbre e a instrução. As sementes são 3100 + índice
da frase, mais 0, 1000 ou 2000. A leitura inicial vem de `runs/expressivo`.
O [custo](../train/policy.py) soma 33% de CER, 28% de WER, 14% de distância
de extensão e movimento de F0, 15% de excesso de pausa e 10% de penalidade
por duração, com limites em cada termo. Whisper Small participa da escolha,
enquanto o Turbo reavalia o texto da leitura escolhida. São reconhecedores
da mesma família. O modo adicional demanda até três sínteses por frase.

Para reconstruir o [relatório em PDF](../paper/sopro.pdf), use macOS com
Georgia e Arial instaladas e os resultados acima em `results/`.

```sh
uv run --no-project --python 3.12 --with reportlab python paper/report.py
```
