"""Generate the technical report from the published measurements, on macOS."""

import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


def data(name):
    return json.loads(Path("results/" + name + ".json").read_text())


fonts = Path("/System/Library/Fonts/Supplemental")
for name, filename in [
    ("Serif", "Georgia"),
    ("Bold", "Arial Bold"),
    ("Body", "Arial"),
    ("Heading", "Georgia Bold"),
]:
    pdfmetrics.registerFont(TTFont(name, fonts / (filename + ".ttf")))
W, H = A4
ink = "#171733"
indigo = "#302074"
orange = "#C33A1A"
soft = "#F2EFE9"
doc = Canvas("paper/sopro.pdf", pagesize=A4)
doc.setTitle("Sopro | Voz conversacional em português brasileiro")
doc.setAuthor("Davi Antonio de Oliveira + GPT 6.3 Astra (crédito de assistência de IA)")


def txt(x, y, t, size=10, font="Body", color=ink):
    doc.setFont(font, size)
    doc.setFillColor(HexColor(color))
    doc.drawString(x, y, t)


def line(y):
    doc.setLineWidth(0.55)
    doc.setStrokeColor(HexColor("#C5BFD1"))
    doc.line(49, y, W - 49, y)


def page(n, tag, title):
    global cursor
    doc.drawImage("docs/logo.png", 49, H - 58, 29, 29)
    txt(86, H - 47, "VOGAL LAB    /    SOPRO", 9, "Bold", indigo)
    txt(399, H - 47, "RELATÓRIO TÉCNICO     01", 9, "Bold", indigo)
    line(H - 70)
    txt(49, H - 94, tag.upper(), 9, "Bold", orange)
    txt(49, H - 133, title, 24, "Heading", ink)
    line(47)
    txt(49, 28, "Vogal Lab     •     Dezembro de 2026", 9, "Body", indigo)
    txt(506, 28, f"0{n} / 05", 9, "Bold", indigo)
    cursor = H - 153


def finish():
    print("bottom", round(cursor, 1))
    assert cursor >= 50
    doc.showPage()


def p(s, size=11, gap=12, font="Serif"):
    global cursor
    a = Paragraph(
        s,
        ParagraphStyle(
            "block",
            fontName=font,
            fontSize=size,
            leading=size * 1.46,
            textColor=HexColor(ink),
        ),
    )
    _, h = a.wrap(W - 98, 720)
    cursor -= h
    a.drawOn(doc, 49, cursor)
    cursor -= gap


def h(s):
    global cursor
    cursor -= 17
    txt(49, cursor, s, 13, "Bold", indigo)
    cursor -= 9


def table(rows, marks):
    global cursor
    for i, row in enumerate(rows):
        cursor -= 24
        doc.setFillColor(HexColor(indigo if i == 0 else soft if i % 2 else "#FBFAF7"))
        doc.rect(49, cursor, W - 98, 24, fill=1, stroke=0)
        for j, label in enumerate(row):
            x = marks[j]
            font = "Bold" if i == 0 or j == 0 else "Body"
            assert (
                pdfmetrics.stringWidth(label, font, 9.2)
                < (marks + [548])[j + 1] - x - 3
            ), (label, x)
            txt(x, cursor + 8, label, 9.2, font, "#FFFFFF" if not i else ink)
    cursor -= 13


def pct(x):
    return f"{x * 100:.2f}%".replace(".", ",")


def num(x):
    return f"{x:.3f}".replace(".", ",")


def delta(x):
    v = x["delta"] * 100
    a, b = x["percentile_95"]
    return f"{v:+.2f} pp".replace(
        ".", ","
    ), f"[{100 * a:+.2f}, {100 * b:+.2f}] pp".replace(", ", " a ").replace(".", ",")


pros = data("prosody")
base = data("base")["summary"]
final = data("final")["summary"]
changes = data("changes")["after_minus_before"]
tim = data("final-time")
paired = data("paired")["summary"]

page(1, "Síntese local em português brasileiro", "Sopro e a prosódia da conversa")
p("Davi Antonio de Oliveira  +  GPT 6.3 Astra", 13, 4, "Bold")
p(
    "“GPT 6.3 Astra” identifica a assistência de IA por convenção editorial. O nome não certifica a versão da ferramenta utilizada. Relatório de engenharia sem revisão por pares.",
    9.5,
    12,
    "Body",
)
h("Resumo")
p(
    "Uma voz pode pronunciar todas as palavras de uma pergunta e ainda soar como uma leitura. Investigamos três aspectos dessa diferença no português brasileiro. O primeiro é o ritmo de cada frase. O segundo é o movimento da frequência fundamental. O terceiro é a escolha de uma interpretação compatível com o texto."
)
p(
    f"Adaptamos o Kokoro-82M [1] com dois bancos de estilo e um controlador residual de {pros['weights']:,} parâmetros ajustáveis. Para cada frase do corpus de fala lida, o alvo representa a diferença entre a gravação e uma leitura gerada pela base. Exportamos um grafo ONNX que modifica as durações e o contorno melódico antes da síntese.".replace(
        "3,", "3."
    )
)
p(
    f"No Apple M4 Pro, a síntese compacta consumiu {num(tim['rtf'])} segundo de processamento por segundo de áudio. Em 40 leituras reservadas, o Whisper Small [4] mediu {pct(base['wer'])} de erro de palavras na base e {pct(final['wer'])} no Sopro. Também comparamos duas opções maiores, Qwen3-TTS [5] e VoxCPM2 [6]."
)
intervals = data("paired-interval")
ip = intervals["pitch"]
it = intervals["log_duration"]
p(
    f"Na comparação acústica, a adaptação reduziu o erro de altura em {pct(ip['relative_reduction'])} e o erro do log da duração em {pct(it['relative_reduction'])}. Em 10 mil reamostragens dos {intervals['text_ids']} textos, o intervalo percentil de 95% da diferença entre erros (Sopro menos base) foi de {num(ip['percentile_95'][0])} a {num(ip['percentile_95'][1])} semitom para altura e de {num(it['percentile_95'][0])} a {num(it['percentile_95'][1])} para o log da duração. Mantivemos juntos todos os grupos do mesmo texto.",
    10.5,
)
h("O que a comparação consegue medir")
p(
    "Os testes automáticos medem erros de transcrição, tempo de processamento e diferenças acústicas. Um ouvinte pode preferir uma leitura menos regular. Para investigar essa questão, disponibilizamos um teste cego de preferência e outro de identificação entre voz humana e sintética. Este relatório não apresenta um estudo de ouvintes."
)
h("Escopo")
p(
    "Usamos duas vozes sintéticas por modo, chamadas Luma e Bento. Os nomes identificam posições na interface. Os timbres mudam entre os motores. Os textos são curtos, em português brasileiro. Conversas longas, sobreposição de falas e representatividade regional permanecem questões em aberto.",
    10.5,
)
finish()
page(2, "Método", "Aprender a diferença de leitura")
h("Pares de treinamento")
p(
    f"Extraímos medidas de {pros['extracted']} gravações do treino PT-BR de FLEURS [2]. Após parear por frase e categoria de voz, restaram {pros['paired']} leituras. A divisão usa o último dígito do identificador do texto. Todas as gravações do mesmo texto ficam juntas."
)
table(
    [["Partição", "Gravações", "Frases únicas", "Horas"]]
    + [
        [
            name,
            str(pros["samples"][i]),
            str(pros["unique_texts"][i]),
            num(pros["hours"][i]),
        ]
        for i, name in enumerate(["Treino", "Validação", "Teste interno"])
    ],
    [59, 199, 314, 452],
)
h("Duração e frequência fundamental")
p(
    "O Praat mede F0 a cada 10 ms, entre 70 e 420 Hz. Medimos o intervalo entre o primeiro e o último quadro com voz. Em oito janelas temporais, calculamos a mediana da altura em semitons em relação à mediana global. Centralizamos o vetor para separar o contorno do registro médio do locutor."
)
p(
    "O alvo de duração é log(duração humana / duração sintética). Para a curva, subtraímos o vetor da base do vetor humano. O modelo recebe oito janelas de 15 atributos do texto e da categoria vocal. Uma projeção de 32 canais alimenta um bloco residual com vizinhança de três janelas e ativação tanh. O contexto local estima os oito resíduos melódicos e o contexto médio estima a duração."
)
p(
    f"Usamos AdamW, taxa 0,002, lote 64 e perda pseudo-Huber. A validação selecionou a época {pros['epoch']} entre {pros['epochs_run']} executadas. Limitamos o ajuste do log da duração a ±0,07 e o da curva a ±1,5 semitom. O controlador ajusta a velocidade antes do arredondamento e interpola os ganhos na entrada do decodificador."
)
h("Seleção acústica")
p(
    "Duas misturas de quatro vetores por voz separam timbre e prosódia. Três rodadas com 20, 15 e nove candidatos usaram, respectivamente, 12, 36 e 72 textos distintos. Das 2.856 sínteses, selecionamos três finalistas por voz. Na calibração, 12 frases e até 75 leituras por voz levaram à força de 0,70 para ambas.",
    10.4,
)
finish()
page(3, "Resultados", "Fidelidade e custo de inferência")
p(
    "Lemos 20 textos originais em modo natural, sem classificação de emoção. As duas leituras de cada texto entram juntas em cada uma das dez mil reamostragens bootstrap. WER e CER dividem o total de edições pelo número de palavras ou caracteres da referência. Na CER, espaços são removidos. As métricas dependem do reconhecedor."
)
rows = [["Sistema", "WER Small", "CER Small", "WER Turbo", "CER Turbo"]]
for mode, name in [
    ("base", "Kokoro"),
    ("final", "Sopro"),
    ("expressivo", "Expressivo"),
    ("conversa", "Conversa"),
]:
    r = data(mode)["summary"]
    b = data(mode + "-turbo")["summary"]
    rows.append([name, pct(r["wer"]), pct(r["cer"]), pct(b["wer"]), pct(b["cer"])])
table(rows, [59, 167, 257, 351, 445])
h("Efeito do Sopro compacto em relação à base")
rows = [["Reconhecedor", "Métrica", "Diferença", "Intervalo de 95%"]]
for variant, label in [("changes", "Small"), ("changes-turbo", "Large v3 Turbo")]:
    for metric, v in data(variant)["after_minus_before"].items():
        rows.append([label, metric.upper(), *delta(v)])
table(rows, [59, 197, 280, 375])
p(
    "Valores negativos indicam menos erros. O Small participou da busca de estilo e o Turbo ficou fora. Com o Small, toda a diferença vem de uma única frase, a da geleia de jabuticaba. Nas duas condições, 36 de 40 leituras tiveram transcrição exata.",
    10,
)
h("Comparação com a gravação da mesma frase")
p(
    f"Agrupamos as referências por frase de até 210 caracteres e categoria de voz, tomando a média de cada grupo. Em {paired['valid']} de {paired['samples']} grupos com medidas nas duas versões, o erro absoluto médio do contorno foi de {num(paired['base']['pitch'])} semitom na base e {num(paired['final']['pitch'])} na adaptação. Para o log da duração, os erros foram {num(paired['base']['log_duration'])} e {num(paired['final']['log_duration'])}. Estes valores vêm do áudio sintetizado. A mesma frase admite várias interpretações plausíveis."
)
p(
    f"No modo compacto, RTF de {num(tim['rtf'])} no conjunto, percentil 95 de {num(tim['p95_rtf'])} por leitura e pico de memória residente de {tim['rss_mib']:.0f} MiB. Medimos uma sessão aquecida, CPU com cinco threads, WAV mono a 24 kHz. Downloads, reconhecimento e gravação em disco ficam fora do cronômetro.",
    10,
)
finish()
page(4, "Expressividade", "A mesma frase, outra intenção")
h("Controle da interpretação")
p(
    "Anotamos 240 textos em seis classes. Em 48 exemplos de desenvolvimento, o classificador lexical acertou 21 e o classificador com MiniLM multilíngue acertou 35. Selecionamos o segundo. O usuário pode escolher uma emoção explicitamente. Os exemplos de desenvolvimento não são uma estimativa independente de generalização."
)
p(
    "Em 96 leituras com Qwen3-TTS, medimos a variação em relação à mesma frase neutra. Para alegria e tristeza, calibramos a mudança de registro com estatísticas de seis atores do emoUERJ [3]. Outros dois atores foram reservados para escuta. O corpus é interpretado e a escolha das frases se correlaciona com as emoções. Nenhuma gravação humana serviu de referência para imitar uma identidade."
)
p(
    "No modo Expressivo, três instruções por frase e voz produziram 1.152 leituras. Ajustamos uma regressão regularizada para escolher uma instrução, mas a instrução fixa de índice zero teve o menor custo para ambas as vozes e foi mantida. Conversa usa referências sintetizadas pelo VoxCPM2 a partir de descrições. Os pesos desses dois motores permanecem congelados."
)
h("Preservar a diferença entre alegria e tristeza")
p(
    "O primeiro ajuste limitava os dois deslocamentos de altura de forma independente. Como a mediana masculina estava acima do registro neutro nas duas condições, esse limite aproximou demais as interpretações. Passamos a limitar o centro do par e sua distância separadamente. A curva final externa fica entre −2,5 e +2,5 semitons.",
    10.4,
)
rows = [["Voz", "Ajuste inicial", "Ajuste final", "Reserva inicial", "Reserva final"]]
for v in ("luma", "bento"):
    values = [
        data(k + "-sopro")["alegre_minus_triste_median"][v]["higher_st"]
        for k in ("independent", "contrast", "holdout-independent", "holdout-contrast")
    ]
    rows.append([v.capitalize(), *map(num, values)])
table(rows, [59, 132, 237, 334, 442])
p(
    "Mediana das diferenças de F0 em semitons, alegre menos triste, por voz e texto. Usamos seis frases de ajuste e outras seis reservadas. Cada versão também leu as frases no registro natural. Nas 36 leituras de reserva por versão, o WER do Small foi 2,50% em ambas. Uma diferença maior de altura não garante melhor atuação.",
    10.4,
)
finish()
page(5, "Escuta e limites", "Quando a síntese se entrega")
h("Escolher uma entre três tomadas")
retakes = data("takes-turbo")["summary"]
single = data("expressivo-turbo")["summary"]
ci = delta(data("takes-changes")["after_minus_before"]["wer"])[1]
p(
    f"No Expressivo, variamos a semente e usamos o Whisper Small, a duração, as pausas e a curva melódica para escolher entre três leituras. O Turbo mediu {pct(single['wer'])} de WER na primeira tomada e {pct(retakes['wer'])} após a escolha. O intervalo de 95% da diferença foi {ci}. Este diagnóstico adicional reutiliza os 20 textos de avaliação.",
    10.8,
)
h("Auditoria exploratória por IA")
p(
    "O teste de identificação nivela o volume ativo e sorteia o lado de cada gravação em 12 pares. Usamos uma instância de IA por modo de síntese, com os áudios e sem gabarito. Em cada modo, a instância identificou a gravação humana em todos os 12 pares. As mesmas referências dos dois atores foram reutilizadas. Ruído de fundo, respiração e características do microfone podem revelar a origem da fala.",
    10.8,
)
p(
    "Em outra tarefa, um agente preferiu seis vezes cada um dos dois motores maiores. Escolheu o primeiro áudio em nove dos 12 pares. As instâncias de IA compartilham a mesma família de modelo. Não houve participantes humanos e os resultados não estimam a preferência de pessoas.",
    10.8,
)
h("O que falta medir")
p(
    "O próximo estudo requer ouvintes brasileiros independentes, mais falantes e gravações comparáveis. É preciso definir a margem de equivalência antes da coleta e separar identificação de origem, naturalidade, sotaque e adequação da emoção. O repositório contém os dois testes de escuta e os protocolos.",
    10.4,
)
h("Referências e material para reprodução")
for i, (title, url) in enumerate(
    [
        (
            "Hexgrad. Kokoro-82M, versão 1.0.",
            "https://huggingface.co/hexgrad/Kokoro-82M",
        ),
        ("Conneau et al. FLEURS, 2022.", "https://arxiv.org/abs/2205.12446"),
        (
            "Germano et al. emoUERJ, 2021. CC BY 4.0.",
            "https://doi.org/10.5281/zenodo.5427549",
        ),
        (
            "Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision, 2022.",
            "https://arxiv.org/abs/2212.04356",
        ),
        (
            "Qwen Team. Qwen3-TTS Technical Report, 2026.",
            "https://arxiv.org/abs/2601.15621",
        ),
        (
            "OpenBMB. VoxCPM2, modelo e documentação.",
            "https://huggingface.co/openbmb/VoxCPM2",
        ),
        (
            "Vogal Lab. Sopro, código, dados autorais e resultados por frase.",
            "https://github.com/davi-1337/sopro",
        ),
    ],
    1,
):
    p(f'<link href="{url}" color="{indigo}">[{i}] {title}</link>', 9.5, 3, "Body")
finish()
doc.save()
