# Diagrama de secuencia de la verificación (versión final)

Muestra qué hilo hace cada cosa. Lo separamos así para que la interfaz no se
quede esperando a un modelo lento: la cámara y el micrófono tienen su hilo, y
Whisper y ECAPA corren en el hilo de análisis.

```mermaid
sequenceDiagram
    actor U as Usuario
    participant UI as Interfaz (bucle principal)
    participant CAM as Hilo de cámara
    participant MP as MediaPipe
    participant SF as YuNet + SFace
    participant MIC as Hilo de audio
    participant AN as Hilo de análisis
    participant FU as Fusión

    U->>UI: Espacio
    loop cuenta atrás (3 s)
        CAM-->>UI: último frame + instante
        UI->>MP: frame
        MP-->>UI: giro, inclinación
    end
    Note over UI: postura en reposo = mediana
    UI->>UI: genera trayectoria aleatoria
    loop reto de trayectoria (~6 s)
        CAM-->>UI: frame
        UI->>MP: frame
        MP-->>UI: giro, inclinación
        UI-->>U: punto + puntero de la cabeza
        opt cada 0,3 s
            UI->>SF: frame
            SF-->>UI: embedding + calidad
        end
    end
    UI->>UI: puntúa la trayectoria
    alt movimiento incorrecto
        UI->>FU: evidencias sin voz
        FU-->>UI: DENEGADO
    else movimiento correcto
        UI->>UI: genera frase aleatoria
        UI-->>U: muestra la frase
        UI->>MIC: empezar a grabar
        loop mientras habla
            MIC-->>UI: nivel (medidor)
            CAM-->>UI: frame
            UI->>MP: frame
            MP-->>UI: apertura de boca (jawOpen)
        end
        MIC-->>UI: fin por silencio
        UI->>AN: audio + serie de la boca
        UI-->>U: «Comprobando…»
        AN->>AN: SNR, segundos con voz
        AN->>AN: Whisper → WER
        AN->>AN: ECAPA → similitud de voz
        AN->>AN: sincronía boca-voz
        AN-->>UI: resultados
        UI->>FU: evidencias (cara, movimiento, frase, boca, voz)
        FU-->>UI: decisión + comprobaciones + consejo
    end
    UI->>UI: registra el intento (logs/intentos.csv)
    UI-->>U: resultado (texto, iconos, color, pitido y voz opcional)
```
