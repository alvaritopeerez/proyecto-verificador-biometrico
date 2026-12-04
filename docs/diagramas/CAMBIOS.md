# Cambios respecto a la propuesta del pitch

En el pitch propusimos que el usuario siguiera una trayectoria y leyera una frase a la vez, con todo en la GPU. Al diseñar las pantallas y probarlo cambiamos esto:

| Cambio | Por qué |
|---|---|
| La frase se lee después de seguir el punto, no a la vez | Leer un texto mientras la cabeza persigue otra cosa obliga a mover los ojos hacia el texto y estropea el seguimiento. La cara se sigue comprobando en las dos partes, así que no se pierde seguridad. |
| Se compara la boca con la voz | Sin esto, alguien delante de la cámara con una grabación del usuario sonando en un altavoz podía pasar la frase. |
| Reto alternativo de parpadeos | Para quien no puede girar el cuello. |
| Modo sin voz con acceso limitado | Para quien no puede hablar, un sitio donde no se puede hablar o un equipo sin micrófono. |
| Además de conceder o denegar, el sistema puede pedir repetir | Si falla por ruido o por poca luz, no tiene sentido tratarlo como a un impostor. Además, si le decimos qué ha pasado, acierta más en el siguiente intento. |
| La GPU es opcional | En CPU los tiempos son asumibles y así funciona en cualquier portátil. |
| El registro de la cara pide posturas distintas | Con cinco fotos iguales de frente, la cara girada durante el reto se parece menos a la del registro. |
| La cámara pide MJPG y la cara no se analiza mientras se procesa la voz | En las primeras pruebas la imagen iba a 9 fps y el análisis de la frase tardaba unos 5,5 s. No mejoró mucho: la webcam no da más de 10 fps y el análisis sigue en unos 5,5 s (memoria, 3.6). |
