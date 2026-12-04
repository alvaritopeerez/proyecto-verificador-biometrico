# Casos de uso (versión final)

Mermaid no tiene diagrama de casos de uso de UML, así que lo hicimos como un
grafo, con los actores a la izquierda y los casos de uso en óvalos. Debajo va
cada caso con sus precondiciones y flujos alternativos.

```mermaid
flowchart LR
    U(["👤 Usuario"])
    A(["🕵️ Atacante"])
    CU1([CU1 Registrarse])
    CU2([CU2 Verificar identidad])
    CU3([CU3 Borrar mis datos])
    CU4([CU4 Ajustar accesibilidad])
    CU2a([CU2a Reto de trayectoria])
    CU2b([CU2b Reto de parpadeos])
    CU2c([CU2c Leer frase aleatoria])
    U --- CU1
    U --- CU2
    U --- CU3
    U --- CU4
    A -. suplanta .- CU2
    CU2 -->|incluye| CU2a
    CU2b -.->|alternativa| CU2a
    CU2 -->|incluye si hay voz| CU2c
```

## CU1 Registrarse

- **Precondición:** cámara funcionando. Micrófono opcional.
- **Flujo principal:** nombre → aviso de datos y consentimiento → 5 fotos guiadas (frente, izquierda, derecha, arriba, frente) → 3 frases leídas → perfil guardado.
- **Alternativos:**
  - El nombre ya existe → para sustituirlo hay que verificarse antes como ese usuario (con la voz, si la tiene registrada).
  - La cara ya está registrada con otro nombre → no se crea el perfil.
  - Mala calidad de imagen (poca luz, borrosa, lejos) → no se toma la foto y se dice por qué.
  - Más de una cara → no se toma la foto.
  - Las fotos no se parecen entre sí → se vuelve a empezar (posible cambio de persona).
  - Frase con ruido, sin voz o mal leída → se repite esa frase con el motivo.
  - Sin micrófono o sin modelos de voz → registro solo con cara (acceso limitado después).

## CU2 Verificar identidad

- **Precondición:** usuario registrado y no bloqueado.
- **Flujo principal:** elegir usuario → instrucciones → cuenta atrás (postura en reposo) → seguir el punto → leer la frase → resultado.
- **Alternativos:**
  - Falla la prueba de movimiento → denegado, sin pedir la frase.
  - Frase distinta con poco ruido → denegado (posible grabación). Con mucho ruido → repetir.
  - Boca quieta mientras suena la voz → denegado.
  - Cara y voz en conflicto → denegado o repetir, según la calidad de la señal que falla.
  - Usuario sin voz registrada o con `X` → solo cara con umbral más alto → acceso limitado.
  - 3 fallos → bloqueo de 60 s.

## CU3 Borrar mis datos

- Elegir usuario → verificarse como él (mismo reto que CU2) → confirmar con `S` → se borra su carpeta (embeddings y metadatos).
- Si la verificación falla, no se borra nada.
- Si el usuario tiene voz registrada, hace falta la verificación completa: el acceso limitado sin voz no sirve para borrar ni para sustituir. Quien se registró sin voz lo hace solo con la cara.

## CU4 Ajustar accesibilidad

- `+`/`-` tamaño del texto, `C` alto contraste, `H` instrucciones habladas, `A` reto de parpadeos en lugar de girar la cabeza, `X` sin voz.
