# Evaluación del verificador

Intentos registrados: 52. Datos de logs/intentos.csv (intentos reales).

## Resultados por tipo de intento

| tipo | n | aceptados | tasa de aceptación | t. análisis p50 | t. total p50 | t. total p90 | fps |
|---|---|---|---|---|---|---|---|
| audio_grabado | 6 | 0 | 0 % | 5.45 s | 18.3 s | 20.9 s | 10 |
| foto | 5 | 0 | 0 % | 0.06 s | 6.4 s | 6.4 s | 9 |
| genuino | 11 | 4 | 36 % | 5.45 s | 18.5 s | 21.8 s | 9 |
| genuino_v2 | 9 | 4 | 44 % | 4.55 s | 18.0 s | 18.4 s | 9 |
| genuino_v3 | 10 | 8 | 80 % | 4.87 s | 18.0 s | 19.3 s | 9 |
| impostor | 6 | 0 | 0 % | 5.41 s | 18.8 s | 19.4 s | 10 |
| video | 5 | 0 | 0 % | 0.04 s | 6.4 s | 6.4 s | 10 |

Para «genuino», 1 − tasa de aceptación es la tasa de falso rechazo (FRR). Para los ataques, la tasa de aceptación es la tasa de ataques que se cuelan.

## Por qué se rechazó cada intento

**audio_grabado**
- La frase dicha no es la que se pedía: 5
- No se ha oído la frase: 1

**foto**
- No se ha superado la prueba de vida: 5

**genuino**
- La frase dicha no es la que se pedía: 3
- La voz no parece salir de la persona que está delante: 2
- No se ha superado la prueba de vida: 1
- La cara coincide pero la voz no: 1

**genuino_v2**
- La voz no parece salir de la persona que está delante: 3
- No se ha superado la prueba de vida: 2

**genuino_v3**
- No se ha superado la prueba de vida: 2

**impostor**
- Ni la cara ni la voz coinciden con el usuario: 5
- No se ha superado la prueba de vida: 1

**video**
- No se ha superado la prueba de vida: 5

## Umbral de cara (genuino frente a impostor)

- Intentos: 11 genuinos, 6 de impostor
- Con el umbral actual (0.363): FRR 0 %, FAR 0 %
- EER 0 % con umbral 0.132

## Umbral de voz (genuino frente a impostor)

- Intentos: 10 genuinos, 5 de impostor
- Con el umbral actual (0.450): FRR 40 %, FAR 0 %
- EER 25 % con umbral 0.312

## Tipos sin datos

No hay intentos de: clon_voz.

![evaluacion_cara.png](evaluacion_cara.png)

![evaluacion_voz.png](evaluacion_voz.png)
