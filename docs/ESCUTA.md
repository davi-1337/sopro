# O que deu para ouvir

As duas experiências locais respondem a perguntas diferentes.

- [Identificação](../human/README.md) coloca uma gravação humana do emoUERJ e uma leitura sintética da mesma frase lado a lado. A escolha é obrigatória.
- [Preferência](../listening/README.md) usa duas leituras sintéticas. O ouvinte pode preferir A, B ou declarar empate.

## Auditoria exploratória por IA

Um agente de IA por condição recebeu os áudios, o texto e a tarefa, sem acesso
à chave de respostas. As instâncias pertencem à mesma família de modelo e
foram executadas em contextos separados. A posição foi sorteada antes da
avaliação. As escolhas foram salvas antes de conferir o gabarito.

| Tarefa | Pares | Resultado |
| --- | ---: | --- |
| Identificar gravação humana contra Sopro | 12 | 12 acertos |
| Identificar gravação humana contra Expressivo | 12 | 12 acertos |
| Identificar gravação humana contra Conversa | 12 | 12 acertos |
| Preferir uma leitura sintética | 12 | 6 Expressivo e 6 Conversa |

A [contagem](../results/listening-ai.json) é descritiva. As três condições
de identificação compartilham as mesmas referências humanas. Há só dois
atores reservados. Ruído do ambiente, respirações, finais abruptos, timbre e
qualidade do microfone foram pistas mencionadas. A ordem de apresentação pode
ter influenciado a preferência. Em nove dos doze pares o agente escolheu a
primeira leitura que ouviu.

Não houve participantes humanos nesta rodada. Uma sessão com agentes não
estima a preferência de falantes brasileiros, a taxa de acerto de pessoas
ou uma nota MOS. Para avaliar equivalência perceptiva, será necessário definir
uma margem antes da coleta, variar locutores e condições de gravação e estimar
a incerteza por ouvinte e por frase. Os aplicativos guardam os votos no
navegador e permitem exportar as respostas.
