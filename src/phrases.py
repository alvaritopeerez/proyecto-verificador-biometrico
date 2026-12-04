"""Frases aleatorias para el reto de voz.

La frase se genera en el momento combinando listas de palabras, así que un
atacante no puede tenerla grabada de antes. Con las listas actuales salen
16 x 16 x 16 x 16 = 65.536 combinaciones (más las tres plantillas).

Criterios para elegir las palabras: castellano corriente, sin números (Whisper
a veces escribe "7" y otras "siete"), sin nombres propios y sin palabras que
suenen casi igual que otra de la misma lista.
"""
import random

SUJETOS = ["el gato", "mi vecina", "un pintor", "la abuela", "el cartero", "una vaca",
           "el piloto", "mi primo", "la jueza", "un panadero", "el payaso", "la maestra",
           "un pirata", "el cocinero", "la doctora", "un turista"]
VERBOS = ["compra", "esconde", "dibuja", "pierde", "lava", "regala", "busca", "rompe",
          "vende", "guarda", "pinta", "encuentra", "lleva", "prueba", "mira", "arregla"]
OBJETOS = ["una bufanda roja", "un paraguas viejo", "la mesa de madera", "un reloj dorado",
           "una caja de galletas", "el sombrero azul", "una lámpara rota", "la llave grande",
           "un libro de cocina", "una maleta verde", "el espejo redondo", "una bicicleta nueva",
           "un tarro de miel", "la silla blanca", "una guitarra", "el mapa del tesoro"]
LUGARES = ["en la playa", "detrás del mercado", "junto al río", "en el tejado",
           "dentro del armario", "en la estación", "al lado del puente", "en el jardín",
           "bajo la lluvia", "en la biblioteca", "frente al museo", "en la cocina",
           "cerca del faro", "en el ascensor", "por la tarde", "antes de cenar"]

PLANTILLAS = ("{s} {v} {o} {l}", "{l} {s} {v} {o}", "{s} {v} {o} {l} otra vez")


def random_phrase(rng=None):
    rng = rng or random.SystemRandom()
    text = rng.choice(PLANTILLAS).format(s=rng.choice(SUJETOS), v=rng.choice(VERBOS),
                                         o=rng.choice(OBJETOS), l=rng.choice(LUGARES))
    return text[0].upper() + text[1:] + "."


def distinct_phrases(n, rng=None):
    """n frases sin repetir ninguna palabra de contenido entre ellas (para el
    registro, así las muestras de voz cubren más sonidos distintos)."""
    rng = rng or random.SystemRandom()
    pools = [rng.sample(lst, n) for lst in (SUJETOS, VERBOS, OBJETOS, LUGARES)]
    out = []
    for i in range(n):
        text = PLANTILLAS[0].format(s=pools[0][i], v=pools[1][i], o=pools[2][i], l=pools[3][i])
        out.append(text[0].upper() + text[1:] + ".")
    return out
