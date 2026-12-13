"""Alternative acting directions used to train the speech policy."""

PT = {
    "natural": "Fale baixinho com alguém que você conhece bem. Converse sem pressa, com ritmo solto e espontâneo.",
    "alegre": "Deixe o sorriso aparecer na voz, com carinho e alegria sincera. É uma boa notícia que só vocês dois entendem.",
    "calma": "Fale devagar, em tom de acolhimento, dando espaço para a outra pessoa responder.",
    "surpresa": "Primeiro vem o espanto, depois a ficha cai. Uma pausa curtinha e uma subida de tom, como numa conversa de verdade.",
    "triste": "Fale com a voz embargada de leve, sem dramatizar, como se estivesse contando um segredo difícil a um amigo.",
    "empolgada": "Conte com entusiasmo e energia de quem mal pode esperar. Destaque as palavras importantes com um sorriso na voz.",
}
SHORT = {
    "natural": "casual, sharing an ordinary thought",
    "alegre": "smiling with quiet delight",
    "calma": "soft, relaxed, reassuring",
    "surpresa": "taken by surprise, with a sudden pitch lift",
    "triste": "very personal, restrained, a little heartbroken",
    "empolgada": "eager, bright and joyfully excited",
}


def settings(index, emotion):
    if index == 0:
        return None, 0.76
    if index == 1:
        return "Português do Brasil. É um áudio de celular para um amigo. " + PT[
            emotion
        ], 0.8
    if index == 2:
        return "Native Brazilian Portuguese. Conversational delivery, " + SHORT[
            emotion
        ] + ". Fluid connected speech, very short pauses. Clean recording.", 0.86
    raise ValueError(index)
