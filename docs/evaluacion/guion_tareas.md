# Guion de la prueba con usuarios

Sesiones de 10-15 minutos con una persona cada vez. Como pide el enunciado, le damos la tarea sin explicarle cómo se usa y miramos sin ayudar. Al menos tres personas.

## Antes de empezar (2 min)

1. Leer con la persona el consentimiento (`consentimiento.md`) y que lo firme. Solo mayores de edad.
2. Borrar `logs/intentos.csv` de pruebas anteriores o arrancar con una etiqueta propia para cada participante: `python src/main.py --etiqueta usuario_P1`.
3. Dejar la aplicación en el menú, con la ventana a pantalla completa y el portátil a la altura habitual.
4. Decir solo esto:

> «Esto es un sistema para entrar en una cuenta con la cara y la voz, como lo usaría un banco o una consulta médica online. Te voy a dar unas tareas. No te puedo ayudar: haz lo que creas y, si puedes, ve diciendo en voz alta lo que piensas. No te estoy evaluando a ti, sino al sistema.»

## Tareas

| # | Tarea que se lee al participante | Se da por completada cuando | Tiempo máx. |
|---|---|---|---|
| T1 | «Date de alta en el sistema con tu nombre.» | Sale la pantalla «Registro completado» | 5 min |
| T2 | «Ahora entra en tu cuenta.» | Sale «Acceso concedido» (o se agotan los intentos) | 3 min |
| T3 | «Imagina que no puedes girar bien el cuello. Entra otra vez sin girarlo.» | Encuentra y supera el reto de parpadeos | 3 min |
| T4 | «Haz que el texto se vea más grande.» | Pulsa `+` (o se rinde) | 1 min |
| T5 | «Ya no quieres que el sistema tenga tus datos. Bórralos.» | El usuario desaparece de la lista | 2 min |

Si una tarea no se completa en el tiempo máximo, se apunta como no completada y se pasa a la siguiente. Si la persona se bloquea del todo, se le da una sola pista y se apunta como «con ayuda».

## Qué observar y apuntar (en `hoja_observacion.md`)

- Tiempo de cada tarea y si se completa sin ayuda, con ayuda o no se completa.
- Número de intentos de verificación y por qué falló cada uno (sale en la pantalla de resultado y en `logs/intentos.csv`).
- Dónde duda o se queda parada (qué pantalla, qué buscaba).
- Si sigue el punto con la cabeza o solo con los ojos.
- Si lee la frase de forma natural o la lee rápido o bajo.
- Si entiende el resultado: preguntar al final «¿Por qué crees que te ha dejado / no te ha dejado entrar?».
- Comentarios en voz alta (copiar literal).

## Al terminar (3 min)

Preguntas abiertas:

1. ¿Qué te ha resultado más difícil?
2. ¿Te ha parecido seguro? ¿Te fiarías de él para entrar en tu banco?
3. ¿Hubo algo que no entendieras de lo que te pedía la pantalla?
4. ¿Cambiarías algo?

Escala rápida (1 = nada, 5 = mucho):

- Facilidad de uso: 1 2 3 4 5
- Claridad de las instrucciones: 1 2 3 4 5
- Sensación de seguridad: 1 2 3 4 5
- Comodidad del reto del punto: 1 2 3 4 5
