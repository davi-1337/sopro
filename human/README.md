# De quem é a voz?

Este experimento coloca uma gravação humana e uma síntese da mesma fala lado
a lado. O ouvinte precisa identificar a gravação em cada par. Para comparar
duas sínteses por preferência, use o [outro teste de escuta](../listening/README.md).

## Preparar as referências

Na raiz do projeto, rode

```sh
uv run python -m human.prepare
```

O comando baixa 105 MB do Zenodo e confere o tamanho, o MD5 publicado e o
SHA-256 fixado no código. Os áudios e resultados ficam em `human/private/`,
fora do Git. Depois da primeira preparação é possível trabalhar sem rede.

A preparação lê os 377 WAVs estéreo a 44,1 kHz em memória, calcula a média
dos canais, remove a componente contínua e reamostra por filtro polifásico.
Os arquivos para medição são WAV PCM de 16 bits, mono a 24 kHz. Preservam
as pausas originais e recebem atenuação somente se o pico requerer.
As gravações não são passadas como entrada de condicionamento ao modelo.

O arquivo local `human/private/manifest.jsonl` inclui todos os itens.
Selecione primeiro `accepted == true`. Cada linha contém os seguintes campos.

| Campos | Uso |
| --- | --- |
| `id`, `actor`, `source`, `member` | Código original, código anônimo do ator, DOI e caminho dentro do ZIP |
| `voice` | Correspondência entre categoria da fonte e voz de comparação. O código w corresponde a Luma e m a Bento |
| `source_emotion`, `emotion` | Classe do acervo e mapeamento local para natural, alegre, triste ou raiva |
| `phrase`, `line`, `text` | Índice de 1 a 10 no roteiro, variante da leitura e transcrição. Itens rejeitados podem ter campos nulos |
| `split` | `calibration` usa m01, m02, m03, w01, w02 e w03. `test` reserva m04 e w04 |
| `wav`, `seconds` | Caminho relativo à raiz e duração em segundos |
| `verification` | `both`, `small`, `turbo` ou `rejected`, conforme a verificação do texto |
| `signal_ok`, `accepted` | Aprovação nas verificações do sinal e aprovação final |
| `clip_fraction`, `peak`, `p90_db`, `contrast_db`, `active_fraction` | Nível, saturação e atividade do sinal |

O conjunto fixado nesta versão produz as contagens abaixo.

| Partição | Atores | Total | Sinal aprovado | Sinal e texto aprovados | Sinal e texto com dupla concordância |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibração | 6 | 272 | 265 | 203 | 188 |
| Teste | 2 | 105 | 105 | 95 | 85 |

As duas partições somam 856,07 segundos com texto e sinal aprovados.
A exclusão por transcrição afeta mais algumas expressões, como a tristeza
na categoria feminina. Para medir apenas propriedades do sinal sem
depender do texto, o campo `signal_ok` conserva 370 itens. Separe os
atores de teste antes de calibrar qualquer modelo.

A numeração do arquivo identifica a tomada. Dois arquivos de mesmo sufixo
podem ter **frases diferentes**. Use `text` para pares exatos, `phrase` para
agrupar variantes e `actor` para evitar que várias tomadas da mesma pessoa
deem a ela peso excessivo. Para estimar uma distribuição por emoção, calcule
antes um valor por ator e frase.

## Como os textos foram associados

O depósito lista as dez falas, sem transcrição individual. A associação usa
Whisper Small e Whisper Large v3 Turbo em português, com temperatura zero
e sem dar o roteiro ao reconhecedor. Os códigos e versões estão em
[bench/score.py](../bench/score.py) e [bench/second.py](../bench/second.py).
Dois reconhecedores da mesma família podem errar juntos. A verificação é
automática e não equivale a transcrição humana.

A lista em [align.py](align.py) segue a ordem do depósito, com grafia
corrigida de “geladeira”. [match.py](match.py) acrescenta variantes
observadas, inclusive contrações e diferenças de pronome. Para comparar
as saídas, o código ignora maiúsculas, acentos e pontuação e une “de baixo”.
O rótulo `both` exige concordância exata das duas saídas normalizadas com
uma variante do catálogo. Uma única saída pode confirmar a variante se a
outra diferir por no máximo dois caracteres, apontar para a mesma frase e
não corresponder a outra variante válida. Os demais textos ficam de fora.
A escuta usa exclusivamente itens `both`.

O filtro do sinal exige menos de 0,1% de amostras próximas da saturação
na fonte, percentil 90 dos níveis de quadros de 20 ms de pelo menos
−30 dBFS e diferença de no mínimo 18 dB entre os percentis 90 e 10.
Esse contraste também reflete pausas, portanto não é uma estimativa de
relação sinal-ruído. Consulte as anotações fixas em [references.jsonl](references.jsonl).

Para **refazer a associação** no Apple Silicon, em um checkout de trabalho,
use os comandos abaixo. A preparação normal reaproveita as associações da
versão publicada, sem precisar instalar os reconhecedores.

```sh
uv run --extra lab python -m human.align
uv run --extra lab python -m human.align --turbo
uv run --extra lab python -m human.match
uv run --extra lab python -m human.prepare
uv run --extra lab python -m pytest -q human
```

A execução retoma decodificações existentes em `private/small.jsonl` e
`private/turbo.jsonl`. Use outro diretório de trabalho para testar novos
parâmetros. Executar `human.match` atualiza as anotações rastreadas pelo Git.

## Escuta com uma gravação e uma síntese

```sh
uv run python -m human.listen
```

Abra [o experimento local](http://127.0.0.1:7861/). Para testar um ONNX
próprio, acrescente `--model artifacts/sopro.onnx --render`. Para gerar
as leituras com o modelo expressivo, use

```sh
uv run --extra expressivo python -m human.listen --mode expressivo
```

As leituras são geradas uma vez por modo e ficam em cache dentro de
`private/comparison/`. A opção `--render` recria os pares e o gabarito.
Use outro checkout para criar um novo conjunto se ainda estiver coletando
ou conferindo respostas do anterior.

São 12 pares de escuta, com duas frases distintas por categoria de voz e emoção.
Usa neutralidade, alegria e tristeza. A raiva permanece no manifesto para
análises separadas. A seleção precede a síntese. O código prioriza maior
contraste de sinal até 40 dB e desempata pelo código de arquivo.
Para ambas as leituras, remove o silêncio externo, suaviza os cinco
milissegundos das bordas e iguala o RMS ativo a −22 dBFS, com pico máximo
de 0,94 e a mesma redução nas duas versões se necessário. O navegador
sorteia a ordem dos pares e a posição dos áudios. O gabarito permanece
fora das rotas do servidor.

1. Peça a cada ouvinte que use fones e mantenha o volume estável. Ele
   deve ouvir os dois lados antes de votar, mesmo se estiver em dúvida.
2. Ao terminar, baixe o JSON com as respostas. Mantenha os arquivos de
   cada participante em `human/private/` e reinicie para a pessoa seguinte.
3. Confira as respostas contra a chave local do mesmo modo de geração.

```sh
uv run python -m human.listen --report human/private/ouvinte-01.json
```

Um palpite aleatório tem 50% de chance de acerto. Uma taxa próxima desse
valor em poucos testes não demonstra indistinguibilidade. A acústica da
sala, o equipamento, o sotaque e a recorrência de uma mesma voz podem
revelar a origem. Registre o número de ouvintes, pares e sessões e trate
cada ouvinte como unidade de análise. O teste não mede MOS e não gera
votos automaticamente.

## Fonte, licença e limitações

[emoUERJ — an emotional speech database in Portuguese](https://doi.org/10.5281/zenodo.5427549),
Rodrigo Gregory Bastos Germano, Michel Pompeu Tcheou, Felipe da Rocha
Henriques e Sergio Pinto Gomes Junior, 2021, Universidade do Estado do
Rio de Janeiro. O depósito indica [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Os textos associados, a seleção, os controles de nível e os índices de
frases são adaptações locais. O depósito descreve a participação de oito
atores na gravação das falas para pesquisa de reconhecimento de emoções.
Não disponibiliza autorização individual para imitar a identidade vocal
desses participantes. O protocolo mantém as gravações locais e utiliza
os códigos anônimos do próprio acervo.

O corpus contém falas interpretadas. Cada ator pôde escolher o texto
a interpretar, o que associa certas frases a certas emoções. O teste
reserva pessoas, mas o roteiro pode coincidir entre as partições.
Esse conjunto pequeno não permite generalizar o resultado para conversas
espontâneas, todos os sotaques ou emoção independente do conteúdo.
