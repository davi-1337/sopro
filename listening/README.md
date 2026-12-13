# De ouvido

Compare duas versões sintéticas da mesma fala sem ver qual versão é qual.
A pergunta é qual leitura soa mais natural para a emoção indicada.
O resultado é uma preferência entre duas opções. Não há nota de naturalidade
em escala MOS nem fala humana de referência neste teste.

## Participar

1. Na raiz do projeto, rode `uv run python -m sopro studio` e abra
   [a página de escuta](http://127.0.0.1:7860/ouvir).
2. Se possível, use fones e escolha um volume confortável. Mantenha o
   volume igual para as duas versões.
3. Confira a frase e a emoção. Ouça as duas leituras até o fim. É possível
   pausar, continuar e repetir quantas vezes quiser.
4. Escolha a leitura que prefere ou marque **Empate**. Cada voto leva ao
   próximo par. Depois do último voto, baixe `sopro-escuta.json`.
5. Para começar com outro ouvinte, salve o arquivo e clique em **Nova escuta**.
   A confirmação substitui a sessão anterior.

O navegador embaralha os pares e sorteia qual versão ocupa a posição A em
cada par. Recarregar a página mantém a ordem e os votos completos enquanto
o navegador permitir armazenamento local e o conjunto permanecer igual.
O par em andamento precisa ser ouvido de novo. As respostas ficam em
`localStorage`, na chave `sopro.escuta.v1`. A página não envia votos ao
servidor e não pede dados pessoais.

## Preparar os pares

O estúdio serve a página em `/ouvir` e o script em `/listening/test.js`.
O script lê `/listening/trials.json`, uma lista de objetos como este exemplo.

```json
[
  {
    "id": "luma01",
    "voice": "luma",
    "emotion": "curiosidade",
    "text": "Você reparou como a rua ficou silenciosa?",
    "a": "/listening/audio/luma01-a.wav",
    "b": "/listening/audio/luma01-b.wav"
  }
]
```

Use identificadores únicos e endereços locais distintos para os dois WAVs.
Se trocar os áudios, mude também os identificadores para separar as sessões.
Use a mesma voz, frase, emoção-alvo e nível de reprodução nas duas versões.
A ordem real pode ser inspecionada pelo código e pelos arquivos locais.
O cegamento vale para a apresentação ao ouvinte.

## Interpretar o arquivo

O JSON de versão `1` guarda em `trials` os pares na ordem apresentada. Cada
par inclui os campos do manifesto e os seguintes dados.

| Campo | Significado |
| --- | --- |
| `presentation` | Correspondência entre posições exibidas e arquivos originais |
| `vote` | Escolha exibida, `A`, `B` ou `tie` |
| `selected` | Versão original escolhida, `a`, `b` ou `tie` |

Por exemplo, com `{"A":"b","B":"a"}`, um voto em `A` seleciona o arquivo
`b`. Para contar preferências, use `selected` junto ao identificador do par e
à chave das versões usada ao preparar os áudios. Informe os empates, o número
de ouvintes, o número de pares e as condições de escuta. Não conte várias
frases da mesma pessoa como ouvintes independentes.
