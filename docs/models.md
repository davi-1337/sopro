# Voz conversacional brasileira no Apple Silicon

**Levantamento de 12 de dezembro de 2026.** O alvo é um M4 Pro com 24 GB de memória unificada. Esta nota compara opções de engenharia. Os tempos medidos pelo Sopro pertencem aos relatórios de execução. Os tamanhos abaixo somam os arquivos de cada revisão no Hub, em GB decimais. O consumo de memória inclui ainda o contexto, o decodificador e as ativações.

## O que vale colocar lado a lado

A hipótese mais interessante para português brasileiro é combinar duas vozes sintéticas originais, escolhidas por escuta, com o modelo regional da Resemble. Isso permite testar se ele preserva os timbres e melhora a pronúncia. Em paralelo, um modelo que segue instruções pode interpretar a surpresa, o afeto ou a hesitação diretamente. Vale testar uma frase neutra e outra emocional com o mesmo texto antes de escolher.

| Modelo e licença declarada | O que oferece para o português | Limite a verificar |
|---|---|---|
| [Chatterbox Multilingual V3 pt-BR](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br) · MIT | Ajuste específico para o Brasil, separado da versão de Portugal. A [demonstração oficial](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-pt-br) permite experimentar a pronúncia. | A [conversão MLX](https://huggingface.co/theoracleguy/Chatterbox-Multilingual-pt-br-MLX) precisa de uma referência por timbre e tem uma ressalva de fidelidade no vocoder. |
| [Qwen3-TTS 1.7B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) · Apache-2.0 | Português, vozes predefinidas como Serena e Ryan, instruções de atuação. O [estúdio de demonstração](https://huggingface.co/spaces/Qwen/Qwen3-TTS) aceita texto. | Ouvir em especial as vogais nasais, o ritmo, o sotaque e a estabilidade em turnos curtos. A documentação identifica o idioma sem garantir uma variedade brasileira para cada voz. |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) · Apache-2.0 | Português, 2 bilhões de parâmetros e saída de 48 kHz. Cria um timbre por descrição textual e aceita uma referência em falas seguintes. [Exemplos e instruções MLX](https://huggingface.co/mlx-community/VoxCPM2-8bit). | O timbre pode mudar a cada geração livre. Manter a mesma referência sintética durante a comparação. Medir o custo de 6 e 10 passos de difusão. |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) · Apache-2.0 | Referência compacta a 24 kHz. O [catálogo](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) inclui uma voz feminina e duas masculinas de português brasileiro. | Avaliar a pronúncia do texto pelo fonemizador antes de atribuir à voz uma troca de palavra. |
| [Voxtral 4B TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) · CC BY-NC 4.0 | Dois perfis de português, [pt_female e pt_male](https://huggingface.co/mlx-community/Voxtral-4B-TTS-2603-mlx-6bit). A implementação MLX consultada usa mistral-common com o extra audio. | Verificar o sotaque. A licença não comercial cobre os pesos e as vozes. Manter o experimento separado de artefatos com licença permissiva. |
| [Reverb](https://huggingface.co/software-mansion/Reverb-TTS) e [Phonon PT](https://huggingface.co/gradium/phonon-40m-pt) · CC BY-NC 4.0 | Duas opções compactas de 297M e 40M. A primeira aceita referência com transcrição. A segunda gera áudio incremental de 24 kHz. | Os números de velocidade divulgados pelos autores usam condições próprias. Conferir as condições de acesso e dos componentes de cada modelo. |

A licença de um checkpoint não documenta por si só a autorização de uso da voz de alguém. Para a busca de novos timbres, conservar gravações humanas como referência estatística e aproveitar vozes geradas para os testes de identidade. Registrar a origem e a autorização de qualquer gravação de uma pessoa usada para condicionar um modelo.

## Fidelidade da conversão brasileira

No MLX Audio 0.6.10 inspecionado, o Chatterbox usa a mesma inclinação de 0,1 nas ativações intermediárias e na última ativação de HiFT antes da convolução final. A [implementação de referência](https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/models/s3gen/hifigan.py) passa a inclinação configurada nas camadas intermediárias e usa o padrão do PyTorch na última. A [nota do conversor MLX](https://huggingface.co/theoracleguy/Chatterbox-Multilingual-pt-br-MLX/blob/7e819419d176166101d76b9bfb2205991bdae062/README.md) identifica 0,01 para essa última operação e relata distorção com 0,1.

Antes de comparar vozes, conferir a versão instalada, preservar as operações intermediárias e testar a mudança final com a mesma entrada e a mesma semente. Inspecionar o sinal bruto antes da normalização. Picos excessivos e amostras saturadas podem mascarar ganhos de prosódia. A verificação do conversor cobre uma amostra de diagnóstico.

Na mesma versão da API, a chamada `generate` recebe `lang_code="pt"`, o vetor mono em `audio_prompt` e sua taxa real em `audio_prompt_sr`. O identificador regional vem do checkpoint. Os parâmetros genéricos `voice`, `speed` e `stream` são ignorados nessa implementação. Para comparar emoção, mudar apenas `exaggeration` em um primeiro teste, mantendo a referência e o texto fixos.

## Revisões candidatas verificadas

| Arquivo de origem ou conversão | Revisão | GB |
|---|---|---:|
| [Chatterbox regional MLX](https://huggingface.co/theoracleguy/Chatterbox-Multilingual-pt-br-MLX/tree/7e819419d176166101d76b9bfb2205991bdae062) | 7e819419d176166101d76b9bfb2205991bdae062 | 2,71 |
| [Tokenizador de fala compartilhado](https://huggingface.co/mlx-community/S3TokenizerV2/tree/e0c9886f0e1c35ae85b1f27277416fb19fc72bec) | e0c9886f0e1c35ae85b1f27277416fb19fc72bec | 0,49 |
| [VoxCPM2 8 bits](https://huggingface.co/mlx-community/VoxCPM2-8bit/tree/d52725898a0675703f7f9ddc5a4d1a3cdbb99032) | d52725898a0675703f7f9ddc5a4d1a3cdbb99032 | 3,23 |
| [VoxCPM2 4 bits](https://huggingface.co/mlx-community/VoxCPM2-4bit/tree/dc9e5c187858da5f4a13dc4c247e297339216381) | dc9e5c187858da5f4a13dc4c247e297339216381 | 2,30 |
| [Voxtral 6 bits](https://huggingface.co/mlx-community/Voxtral-4B-TTS-2603-mlx-6bit/tree/11682c79d1bdda7a500fa146276459e3c6e253ad) | 11682c79d1bdda7a500fa146276459e3c6e253ad | 3,50 |
| [Voxtral 4 bits](https://huggingface.co/mlx-community/Voxtral-4B-TTS-2603-mlx-4bit/tree/f98fc91b9cb5adc7dab56102c690458276c14c6a) | f98fc91b9cb5adc7dab56102c690458276c14c6a | 2,54 |

A licença do [tokenizador S3 convertido](https://huggingface.co/mlx-community/S3TokenizerV2) não estava identificada nos metadados do Hub na consulta. Conferir a origem antes de redistribuir esse componente.

## Como escolher

1. Reservar frases fora da busca de vozes e testar os dois timbres nas mesmas condições. Incluir respostas de uma palavra, mudança de intenção, perguntas sem pronome interrogativo e encontros vocálicos.
2. Medir o primeiro áudio utilizável, o tempo de síntese por segundo de fala, a memória de pico e a duração de carregamento em processos independentes. Relatar a latência até o clipe completo quando o motor só oferece blocos completos.
3. Para escuta, padronizar taxa de reprodução, nível e recorte de silêncio sem eliminar pausas internas. Alternar a ordem dos estímulos. Avaliar separadamente naturalidade, emoção, sotaque brasileiro e identidade entre turnos.
4. Para comparar com humanos, incluir gravações autorizadas e equivalentes do mesmo texto, sem pistas de volume ou equipamento. Um teste só entre dois sintetizadores mede preferência relativa. Taxa de erro de palavras, frequência fundamental e velocidade ajudam a explicar falhas. A conclusão sobre naturalidade depende dos ouvintes.
