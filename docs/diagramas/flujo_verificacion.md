# Diagrama de flujo de la verificación (versión final)

```mermaid
flowchart TD
    S([Elegir usuario]) --> B{¿Bloqueado?}
    B -- sí --> BL[Pantalla de bloqueo<br/>espera 60 s] --> M([Menú])
    B -- no --> P[Instrucciones<br/>A: parpadeos · X: sin voz]
    P --> F{¿Se ve una cara?}
    F -- no --> P
    F -- sí --> C[Cuenta atrás 3 s<br/>se mide la postura en reposo]
    C --> R{Tipo de reto}
    R -- trayectoria --> T[Seguir el punto con la cabeza<br/>+ muestras de cara cada 0,3 s]
    R -- parpadeos --> K[Parpadear N veces<br/>N aleatorio entre 2 y 4]
    T --> V1{¿Movimiento correcto?}
    K --> V1
    V1 -- no --> D1[DENEGADO<br/>prueba de vida]
    V1 -- sí --> Q{¿Se usa la voz?}
    Q -- no --> FC{Cara ≥ umbral + 0,10}
    FC -- sí --> LIM[CONCEDIDO LIMITADO]
    FC -- no --> D2[DENEGADO o REPETIR<br/>según la calidad de imagen]
    Q -- sí --> FR[Leer frase aleatoria<br/>grabación con parada automática]
    FR --> AN[Análisis en segundo plano:<br/>Whisper, ECAPA, sincronía boca-voz]
    AN --> W{¿Se ha oído voz?}
    W -- no --> RP1[REPETIR]
    W -- sí --> WER{¿WER ≤ 25 %?}
    WER -- no --> N1{¿SNR < 15 dB?}
    N1 -- sí --> RP2[REPETIR: ruido]
    N1 -- no --> D3[DENEGADO: frase distinta]
    WER -- sí --> LS{Boca y voz}
    LS -- fallo --> D4[DENEGADO: la voz no sale de la persona]
    LS -- ok / dudoso --> ID{Cara y voz ≥ umbral}
    ID -- las dos --> OK[CONCEDIDO<br/>seguridad alta/media/baja]
    ID -- solo cara --> N2{¿SNR baja?}
    N2 -- sí --> RP3[REPETIR: ruido]
    N2 -- no --> D5[DENEGADO: la voz no coincide]
    ID -- solo voz --> N3{¿Imagen mala?}
    N3 -- sí --> RP4[REPETIR: luz / distancia]
    N3 -- no --> D6[DENEGADO: la cara no coincide]
    ID -- ninguna --> D7[DENEGADO]
    D1 & D2 & D3 & D4 & D5 & D6 & D7 & RP1 & RP2 & RP3 & RP4 --> CNT[Intento fallido +1<br/>3 → bloqueo]
```

Nota: si la sincronía sale dudosa y una de las dos identidades queda justo en
el umbral (margen menor que 0,05, ver `margin()` en `fusion.py`), se pide
repetir en lugar de conceder.
