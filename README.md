# UIII Act 8: Preprocesamiento de Imágenes Faciales para Redes Neuronales con OpenCV (`u3-p8-preproc-facial-0091`)

- **Asignatura:** Soluciona problemas de Visión Artificial
- **Profesor:** Manuel Nava
- **Alumno:** Ian Josafat Gutierrez Saucedo
- **Número de Control (NC):** 0091
- **Número de Lista:** 25 (Personaje: **Cate Blanchett**)
- **Código Python:** [`p8_preproc_facial_0091.py`](./p8_preproc_facial_0091.py)
- **Dependencias:** [`requirements.txt`](./requirements.txt)

---

## 1. Estructura del Proyecto

```text
u3-p8-preproc-facial-0091/
├── imagenes-originales/
│   └── cate-blanchett-0091.jpg               # Imagen de entrada (Cate Blanchett - Lista 25)
├── resultados-0091/                        # Evidencias de cada etapa del preprocesamiento
│   ├── 00-imagen-original.jpg
│   ├── 01-canal-verde.jpg
│   ├── 02-escala-grises.jpg
│   ├── 03-deteccion-rostro-ojos.jpg
│   ├── 04-rostro-enderezado.jpg
│   ├── 05-recorte-rostro-padding.jpg
│   ├── 06-redimensionado-cnn-224x224.jpg
│   ├── 07-comparativa-interpolacion.jpg
│   ├── 08-normalizacion-minmax.jpg
│   └── 00-resumen-pipeline-facial-0091.png
├── p8_preproc_facial_0091.py               # Script completo con todos los ejemplos
├── requirements.txt                        # Librerías necesarias
└── README.md                               # Documentación paso a paso con evidencias
```

---

## 2. Vista Consolidada del Pipeline Facial (Ian Josafat Gutierrez Saucedo — NC: 0091)

![Pipeline Completo Preprocesamiento Facial - Cate Blanchett](./resultados-0091/00-resumen-pipeline-facial-0091.png)

---

## 3. Desarrollo Paso a Paso: Imagen Original vs. Resultado en Cada Etapa

### Paso 1. Carga de Imagen BGR y Aislamiento de Canal Verde
- **Función OpenCV:** `img = cv2.imread(ruta, cv2.IMREAD_COLOR)`
- **Explicación:** Carga la fotografía en orden de canales **BGR** `(alto, ancho, 3)` y aísla el canal verde (`img[:, :, 1]`) anulando los canales azul y rojo.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`01-canal-verde.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![01-canal-verde.jpg](./resultados-0091/01-canal-verde.jpg) |

---

### Paso 2. Conversión a Escala de Grises (1 Canal)
- **Función OpenCV:** `img_gray = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)`
- **Explicación:** Reduce la imagen de 3 canales a **1 único canal de intensidad** para simplificar la detección de características faciales y evitar distracciones cromáticas.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`02-escala-grises.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![02-escala-grises.jpg](./resultados-0091/02-escala-grises.jpg) |

---

### Paso 3. Detección de Rostro y Ojos con Haar Cascades
- **Función OpenCV:** `face_cascade.detectMultiScale()` y `eyes_cascade.detectMultiScale()`
- **Explicación:** Localiza el rectángulo delimitador del rostro en verde `(0, 255, 0)` y busca los ojos exclusivamente dentro de esa región de interés marcándolos en blanco `(255, 255, 255)`.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`03-deteccion-rostro-ojos.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![03-deteccion-rostro-ojos.jpg](./resultados-0091/03-deteccion-rostro-ojos.jpg) |

---

### Paso 4. Enderezamiento del Rostro (Alineación Geométrica)
- **Función OpenCV:** `cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1.0)` + `cv2.warpAffine()`
- **Explicación:** Calcula el ángulo de inclinación entre el centro de ambos ojos (`arctan2(dy, dx)`) y rota la fotografía para alinear horizontalmente el rostro.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`04-rostro-enderezado.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![04-rostro-enderezado.jpg](./resultados-0091/04-rostro-enderezado.jpg) |

---

### Paso 5. Recorte del Rostro con Padding (`p = 20`)
- **Función OpenCV:** `crop = img_rotated[y-p+1:y+h+p, x-p+1:x+w+p]`
- **Explicación:** Aísla únicamente la región facial agregando un margen (`padding = 20` píxeles) para conservar rasgos periféricos sin ruido del fondo.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`05-recorte-rostro-padding.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![05-recorte-rostro-padding.jpg](./resultados-0091/05-recorte-rostro-padding.jpg) |

---

### Paso 6. Redimensionamiento Estándar para CNN (`224 × 224`)
- **Función OpenCV:** `cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)`
- **Explicación:** Estandariza el tensor de entrada a `224 × 224` píxeles requerido por arquitecturas de Deep Learning para procesar lotes en GPU.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`06-redimensionado-cnn-224x224.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![06-redimensionado-cnn-224x224.jpg](./resultados-0091/06-redimensionado-cnn-224x224.jpg) |

---

### Paso 7. Comparativa de Métodos de Interpolación
- **Función OpenCV:** `INTER_NEAREST`, `INTER_LINEAR`, `INTER_CUBIC`, `INTER_AREA`
- **Explicación:** Compara visualmente el comportamiento de los 4 algoritmos de interpolación al reescalar el rostro.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`07-comparativa-interpolacion.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![07-comparativa-interpolacion.jpg](./resultados-0091/07-comparativa-interpolacion.jpg) |

---

### Paso 8. Normalización Visual (`NORM_MINMAX`) y Estandarización CNN
- **Función OpenCV:** `cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)`
- **Explicación:** Reescala el rango dinámico de intensidades a `[0, 255]` para corregir contraste y calcula la estandarización estadística `(x - media) / desv` para la red neuronal.

| Imagen Original (`cate-blanchett-0091.jpg`) | Resultado (`08-normalizacion-minmax.jpg`) |
| :---: | :---: |
| ![Original](./imagenes-originales/cate-blanchett-0091.jpg) | ![08-normalizacion-minmax.jpg](./resultados-0091/08-normalizacion-minmax.jpg) |

---

## 4. Salida Ejecutada en Consola

```text
========================================================================
UIII Act 8: Preprocesamiento Facial para Redes Neuronales (OpenCV)
Alumno: Ian Josafat Gutierrez Saucedo | NC: 0091 | Lista: 25
Personaje: Cate Blanchett
========================================================================
1. Dimensiones imagen BGR (alto, ancho, canales): (500, 500, 3)
[GUARDADO] 00-imagen-original.jpg -> shape: (500, 500, 3)
[GUARDADO] 01-canal-verde.jpg -> shape: (500, 500, 3)
2. Dimensiones imagen en escala de grises: (500, 500)
[GUARDADO] 02-escala-grises.jpg -> shape: (500, 500)
3. Rostro detectado en (x=115, y=90, w=270, h=290) | Ojos detectados: 2
[GUARDADO] 03-deteccion-rostro-ojos.jpg -> shape: (500, 500, 3)
4. Angulo calculado entre ojos: 0.00 grados -> Imagen enderezada.
[GUARDADO] 04-rostro-enderezado.jpg -> shape: (500, 500, 3)
5. Recorte facial con padding p=20 -> Dimensiones: (329, 309, 3)
[GUARDADO] 05-recorte-rostro-padding.jpg -> shape: (329, 309, 3)
6. Imagen redimensionada para entrada CNN: (224, 224, 3)
[GUARDADO] 06-redimensionado-cnn-224x224.jpg -> shape: (224, 224, 3)
[GUARDADO] 07-comparativa-interpolacion.jpg -> shape: (180, 720, 3)
[GUARDADO] 08-normalizacion-minmax.jpg -> shape: (224, 224, 3)
7. Tensor normalizado para CNN -> shape: (224, 224, 3) | media: -0.0029 | std: 0.9999

Preprocesamiento facial completado! Todos los resultados guardados en: C:\Users\Alumno\Downloads\uii-act8-0091\u3-p8-preproc-facial-0091\resultados-0091
```

---

**Elaborado por:** Ian Josafat Gutierrez Saucedo | **NC:** 0091 | **Lista:** 25 (Cate Blanchett)
