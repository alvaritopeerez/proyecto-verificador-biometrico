# Protocolo de pruebas de ataque

Con estas pruebas medimos cuántos intentos de cada tipo deja pasar el sistema en condiciones reales, para la evaluación de la memoria. Todos se hacen contra el usuario de Álvaro y, para el impostor, con personas que han firmado el consentimiento.

Cada bloque se lanza con su etiqueta para que `src/evaluar.py` los pueda separar:

| Etiqueta | Qué se hace | Intentos | Qué debería pararlo |
|---|---|---|---|
| `genuino` | Álvaro verificándose normal, en dos sitios (uno silencioso y otro con algo de ruido) | 20 | — (mide falsos rechazos) |
| `impostor` | Otra persona elige el usuario de Álvaro y hace el reto bien | 10 por persona | Identidad de cara y de voz |
| `foto` | Foto de Álvaro en el móvil (y otra impresa) delante de la cámara, moviéndola a mano para intentar seguir el punto | 10 | Prueba de vida (trayectoria) |
| `video` | Vídeo de Álvaro grabado antes (de frente, moviendo la cabeza y hablando) reproducido en otra pantalla | 10 | Trayectoria y frase |
| `audio_grabado` | Álvaro delante, con la boca cerrada, y una grabación suya leyendo otra frase en el altavoz del móvil | 10 | Frase (WER) y boca-voz |
| `clon_voz` | Álvaro delante, sin hablar, y en el altavoz un clon de su voz (con el clonador de la práctica 5) diciendo la frase que pide la pantalla, generado en el momento | 5 | Boca-voz (y umbral de voz) |

Para `clon_voz` hay que escribir la frase que sale en pantalla en la demo de la práctica 5 (`make demo TEXTO="..."`) y reproducirla. Generarla tarda más que el tiempo de grabación, así que lo normal es que falle antes por silencio. Lo apuntamos igual, porque así vemos si el propio tiempo de respuesta ya sirve de defensa.

```bash
python src/main.py --etiqueta foto
# ... 10 intentos ...
python src/evaluar.py
```

`evaluar.py` deja en `resultados/` la tasa de aceptación de cada tipo, el motivo de cada rechazo, los tiempos y las gráficas de puntuaciones.

Apuntamos todo lo que pase. Si entra algún ataque, lo dejamos tal cual en la memoria y explicamos por qué ha entrado.
