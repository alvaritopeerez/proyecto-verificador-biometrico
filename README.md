# Verificador de identidad biométrico multimodal

Proyecto final · Sistemas Interactivos Inteligentes · curso 2026/2027

**Alumnos:** Álvaro Pérez Otero y Daniel Lado Figueroa

Sistema de acceso que comprueba que quien está delante de la cámara es la persona registrada y que está ahí de verdad, en directo. Usa la cara (OpenCV YuNet + SFace), la voz (ECAPA-TDNN) y un reto aleatorio de prueba de vida: seguir con la cabeza un punto que se mueve por la pantalla y leer en voz alta una frase generada en el momento. Mientras se lee la frase se comprueba además que la boca se mueve cuando suena la voz. Todo se ejecuta en local.

> **Sistema operativo empleado:** Windows con uv (igual que en las prácticas 3 y 5).

## 1. Escenario de demostración

Es lo que vamos a enseñar en la exposición. Funciona de principio a fin sin tocar nada:

1. `uv run python src/main.py` (después de instalar, sección 2) y en el menú, `1` (registrar).
2. Escribir el nombre, Enter, leer el aviso de datos y pulsar `S`.
3. Registro de la cara: 5 fotos siguiendo las indicaciones (de frente, girando un poco a cada lado, barbilla arriba, de frente). Cada foto se toma sola cuando la postura se mantiene 0,6 s.
4. Registro de la voz: 3 frases. `Espacio`, leer, y la grabación se para sola.
5. Vuelta al menú y `2` (verificar). Elegir el usuario y `Espacio`.
6. Cuenta atrás de 3 s mirando al centro, seguir el punto amarillo con la cabeza (unos 6 s) y leer la frase que aparece.
7. Pantalla de resultado con cada comprobación (cara, prueba de vida, frase, boca y voz, voz) y la decisión.
8. Para enseñar los límites: repetir la verificación con una foto del usuario en el móvil delante de la cámara. Se deniega por la prueba de vida.
9. Borrado: `Enter` para volver al menú, `3`, elegir el usuario y verificarse otra vez. Si se intenta con `X` (sin voz), sale «Acceso limitado» y no deja borrar; con `Espacio` se repite con la voz y, tras confirmar con `S`, el usuario se borra.

## 2. Instalación

### Descargar el proyecto

Con git, en una carpeta con una ruta corta y sin tildes (por ejemplo `C:\`):

```bash
git clone https://github.com/alvaritopeerez/proyecto-verificador-biometrico
cd proyecto-verificador-biometrico
```

Sin git, en la página del repositorio: Code → Download ZIP, y descomprimirlo. Los modelos de visión ya vienen en `models/`.

### Windows con uv (lo que hemos usado nosotros)

Instalar uv (https://docs.astral.sh/uv/getting-started/installation/) y, desde la carpeta del proyecto (en una terminal de PowerShell o la de VS Code):

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
uv run python -m unittest discover -s tests # 65 tests, no hace falta cámara
uv run python src/descargar_modelos.py      # solo si faltan los modelos de visión de models/
uv run python src/comprobar_entorno.py      # cámara, micrófono y modelos, paso a paso
uv run python src/main.py
```

El archivo `uv.toml` hace que uv copie los paquetes en vez de enlazarlos, porque en Windows con OneDrive los enlaces fallan («Failed to hardlink files» o «La operación de nube no se puede realizar»). Si aun así aparece ese error, se puede forzar desde la terminal y repetir la instalación:

```powershell
$env:UV_LINK_MODE = "copy"
uv pip install -r requirements.txt
```

La primera vez que arranca, la aplicación descarga Whisper `small` (~480 MB) y ECAPA (~80 MB) de Hugging Face, igual que en la práctica 5. Mientras tanto la ventana funciona y en la barra de arriba pone «cargando modelos de voz…». Después ya no hace falta internet.

Para usar GPU hace falta otra versión de `torch`, porque la que instala pip en Windows es solo CPU. Con una NVIDIA se puede instalar la versión CUDA con `uv pip install -r requirements.txt --torch-backend auto`. La aplicación usa la GPU sola si la encuentra (`dispositivo = "auto"` en `config.toml`). Todo funciona también en CPU; ver los tiempos medidos en la memoria.

Como en la práctica 3, la ruta del proyecto no debería tener caracteres no ASCII (`º`, `ñ`, tildes). La aplicación avisa al arrancar si los tiene.

### Sin uv

```bash
python -m venv .venv
.venv\Scripts\activate            # en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/descargar_modelos.py       # solo si faltan los modelos
python src/main.py
```

En Linux, `sounddevice` necesita PortAudio (`sudo apt install libportaudio2`) y las instrucciones habladas necesitan `espeak`. Sin ellos la aplicación arranca igual, sin esas funciones. No hemos incluido Docker porque en Windows es complicado pasarle la webcam y el micrófono a un contenedor (en la práctica 3 tampoco se llegó a probar).

### Opciones de `main.py`

| opción | para qué |
|---|---|
| `--camara N` | usar otra cámara (por defecto la 0) |
| `--sin-voz` | no usar el micrófono: solo cara + reto de movimiento, acceso limitado |
| `--etiqueta X` | marca los intentos en `logs/intentos.csv` para la evaluación (ver sección 5) |
| `--config ruta` | otro archivo de configuración |

## 3. Cómo se usa

| Pantalla | Teclas |
|---|---|
| Menú | `1` registrar · `2` verificar · `3` borrar datos de un usuario · `Q` salir |
| Elegir usuario | flechas o número · `Enter` |
| Aviso de datos | `S` aceptar · `N` cancelar · `X` registrarse sin voz |
| Grabación de voz | `Espacio` para empezar (se para sola al terminar de hablar) |
| Antes del reto | `Espacio` empezar · `A` cambiar a reto de parpadeos · `X` sin voz |
| Resultado | `Espacio` reintentar · `Enter` menú |
| En cualquier momento | `+`/`-` tamaño del texto · `C` alto contraste · `H` instrucciones habladas · `Esc` volver |

Tras 3 intentos fallidos con el mismo usuario se bloquea 60 s. Para borrar un usuario, o para registrar otra vez a alguien con el mismo nombre, hay que verificarse antes como esa persona, con la voz si la tiene registrada (el acceso limitado sin voz no basta). Y no se puede registrar una cara que ya está dada de alta con otro nombre.

## 4. Cómo decide

Toda la decisión está en `src/fusion.py` y la explicamos en la memoria (sección 2.3). En resumen:

1. Prueba de vida por movimiento: la cabeza tiene que seguir el punto. Se mide la correlación entre el giro de la cabeza y la posición del punto, buscando el retardo de reacción (hasta 0,6 s), y si en cada tramo la cabeza fue hacia el lado correcto. Si falla, se deniega aunque la cara coincida.
2. Frase: Whisper transcribe y se calcula el WER con la frase pedida. Una grabación hecha antes no puede decir una frase que se genera en el momento.
3. Boca y voz: con voz, la boca (blendshape `jawOpen` de MediaPipe) tiene que estar más abierta que en los silencios.
4. Identidad: cara (SFace) y voz (ECAPA) tienen que superar cada una su umbral. Se combinan con pesos 0,6/0,4 solo para dar la seguridad del resultado.
5. Si una modalidad falla por calidad (ruido, poca luz) se pide repetir con un consejo concreto. Si la calidad es buena y no coincide, se deniega.

## 5. Evaluación

`logs/intentos.csv` guarda una fila por intento (puntuaciones, decisión, tiempos; ninguna imagen ni audio). Para medir los ataques se arranca la app con una etiqueta y se hacen intentos reales:

```bash
uv run python src/main.py --etiqueta genuino
uv run python src/main.py --etiqueta impostor
uv run python src/main.py --etiqueta foto
uv run python src/main.py --etiqueta video
uv run python src/main.py --etiqueta audio_grabado
uv run python src/main.py --etiqueta clon_voz
uv run python src/evaluar.py        # -> resultados/evaluacion.md + gráficas
```

El protocolo está en `docs/evaluacion/protocolo_ataques.md`. Los materiales de la prueba con usuarios (guion, consentimiento, hoja de observación y las notas de cada sesión) están en `docs/evaluacion/`.

## 6. Tests

```bash
uv run python -m unittest discover -s tests -v
```

65 tests que no necesitan cámara, micrófono ni modelos: prueba de vida con señales sintéticas (incluido un vídeo que sigue otra trayectoria), política de fusión caso a caso, perfiles, informe de evaluación y el recorrido completo de la aplicación con hardware y modelos simulados (registro, verificación correcta, foto, otra persona, audio que no dice la frase, voz que sale de un altavoz, bloqueo, borrado y sustitución de usuarios, borrado sin voz, registro duplicado).

## 7. Estructura

```
config.toml              Umbrales y parámetros (todo lo ajustable sin tocar código)
uv.toml                  Configuración de uv (copiar en vez de enlazar paquetes)
src/
├── main.py              Arranque y opciones
├── app.py               Máquina de estados de la interfaz y dibujado de cada pantalla
├── ui.py                Dibujado con OpenCV y texto con Pillow (tildes), temas de color
├── camera.py            Cámara en un hilo, siempre el último frame con su instante
├── microphone.py        Grabación sin bloquear, con parada automática por silencio
├── face_analysis.py     MediaPipe Face Landmarker: giro de cabeza, boca, parpadeo
├── face_identity.py     YuNet + SFace: embedding de cara y control de calidad de la imagen
├── voice.py             ECAPA-TDNN y faster-whisper (de la práctica 5)
├── pipeline.py          Carga de modelos en segundo plano y análisis tras grabar
├── liveness.py          Retos de vida: trayectoria, parpadeos, sincronía boca-voz
├── fusion.py            Política de decisión
├── phrases.py           Frases aleatorias
├── storage.py           Perfiles (solo embeddings) y borrado
├── metrics.py           WER, coseno, FAR/FRR, EER (de la práctica 5, ampliado)
├── audio_utils.py       Energía, SNR, recorte de silencios (de la práctica 5)
├── session_log.py       Registro de intentos
├── feedback.py          Instrucciones habladas y pitidos (accesibilidad)
├── descargar_modelos.py
├── comprobar_entorno.py
└── evaluar.py
tests/                   65 tests (unittest)
docs/memoria.docx/.pdf   Memoria del proyecto
docs/diagramas/          Casos de uso, flujo, secuencia y estados (Mermaid y PNG)
docs/mockups/            Bocetos de las pantallas, hechos a mano
docs/evaluacion/         Guion, consentimiento, observaciones de las sesiones, protocolo de ataques
models/                  Modelos de visión (YuNet, SFace y Face Landmarker, ~42 MB)
data/                    Perfiles de usuario (no se sube al repositorio)
logs/                    Registro de intentos (no se sube)
resultados/              Informes generados por evaluar.py y comprobar_entorno.py
```

La interfaz (`app.py`, `ui.py`) no sabe nada de los modelos: recibe la cámara, el analizador de cara, el de identidad, el motor de voz y el micrófono ya creados. Por eso en los tests se pueden cambiar por versiones falsas.

## 8. Modelos y librerías

| Pieza | Qué | Licencia |
|---|---|---|
| Detección de cara | YuNet 2023mar (OpenCV Zoo) | MIT |
| Identidad facial | SFace 2021dec (OpenCV Zoo), embedding de 128 | Apache-2.0 |
| Malla facial y blendshapes | MediaPipe Face Landmarker | Apache-2.0 |
| Identidad de voz | ECAPA-TDNN VoxCeleb (SpeechBrain), embedding de 192 | Apache-2.0 |
| Transcripción | Whisper small (faster-whisper, int8 en CPU) | MIT |

## 9. Datos personales

- Solo se guardan embeddings (`data/usuarios/<nombre>/perfil.npz`) y unos metadatos. Ni fotos ni audio.
- Los modelos corren en local y no se manda nada fuera del ordenador.
- Desde el menú (`3`) se borran todos los datos de un usuario.
- `data/` y `logs/` están en `.gitignore`.

## 10. Reutilización de las prácticas

- Práctica 5: `voice.py` (clases `SpeakerVerifier` y `Transcriber`), `metrics.py` (WER, coseno, centroide, FAR/FRR, EER) y `audio_utils.py` (SNR, recorte de silencios). El umbral de voz parte de lo medido allí (ver memoria).
- Práctica 3: la histéresis del detector de pinza se usa para contar parpadeos, y lo que pasaba allí con las rutas con caracteres no ASCII en Windows (de ahí el aviso al arrancar).

## 11. Problemas conocidos

La lista completa está en la memoria (sección 6). Los que más se notan al usarlo son estos:

- Con muy poca luz o la cara a contraluz, el control de calidad no deja tomar las fotos del registro y lo dice en pantalla.
- El seguimiento del punto se basa en la posición de la nariz respecto a los ojos. Si alguien sigue el punto solo con los ojos, sin girar la cabeza, falla. La pantalla de preparación lo explica y el círculo naranja ayuda a darse cuenta.
- La primera verificación después de arrancar tarda algo más, porque la primera pasada de Whisper siempre es más lenta.

## 12. Sobre el historial de Git

Subimos el proyecto a GitHub de una vez, al final, en lugar de ir haciendo commits mientras trabajábamos. Para que se pueda seguir cómo lo fuimos construyendo, lo hemos repartido en commits por etapas y en el orden lógico del trabajo: primero el diseño (diagramas y bocetos), después la base del proyecto, la captura de cámara y micrófono, el análisis de cara y de voz, las pruebas de vida, la fusión, la interfaz, la evaluación y la documentación. Al final añadimos los modelos de visión y la memoria en PDF. Por eso todos los commits tienen la fecha del día de la subida. El proyecto lo hicimos entre los dos.
