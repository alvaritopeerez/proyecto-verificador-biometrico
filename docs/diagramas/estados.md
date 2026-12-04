# Máquina de estados de la aplicación (versión final)

Cada estado corresponde a una pantalla y a un método `_st_<estado>` (lógica)
y `_draw_<estado>` (dibujo) de `src/app.py`. `Esc` vuelve al menú desde
cualquier estado.

```mermaid
stateDiagram-v2
    [*] --> menu
    menu --> nombre: 1
    menu --> seleccion: 2 / 3
    menu --> [*]: Q

    nombre --> consentimiento: Enter (nombre nuevo)
    nombre --> preparacion: Enter (el nombre ya existe: hay que verificarse)
    consentimiento --> registro_cara: S
    consentimiento --> menu: N
    registro_cara --> registro_cara: foto tomada / mala calidad
    registro_cara --> menu: la cara ya está registrada
    registro_cara --> registro_voz: 5 fotos (con voz)
    registro_cara --> registro_fin: 5 fotos (sin voz)
    registro_voz --> registro_voz: frase correcta o repetir
    registro_voz --> registro_fin: 3 frases
    registro_fin --> menu: Enter

    seleccion --> preparacion: verificar o borrar
    borrar_confirmar --> menu: S / N
    seleccion --> bloqueo: usuario bloqueado
    preparacion --> cuenta_atras: Espacio
    cuenta_atras --> reto_movimiento: 3 s
    reto_movimiento --> reto_frase: superado y con voz
    reto_movimiento --> analizando: fallado o sin voz
    reto_frase --> analizando: fin por silencio
    analizando --> resultado: hilo de análisis terminado
    analizando --> borrar_confirmar: verificado para borrar
    analizando --> consentimiento: verificado para sustituir
    resultado --> preparacion: Espacio (reintentar)
    resultado --> menu: Enter
    bloqueo --> menu: tiempo cumplido / Enter
```
