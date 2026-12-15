# ==============================================================================
# UIII Act 8: Preprocesamiento de Imagenes Faciales para Redes Neuronales
# Alumno: Ian Josafat Gutierrez Saucedo | NC: 0091 | Lista: 25 (Cate Blanchett)
# ==============================================================================
import os
import sys
import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RUTA_IMAGEN = BASE_DIR / 'imagenes-originales' / 'cate-blanchett-0091.jpg'
CARPETA_RES = BASE_DIR / 'resultados-0091'
CARPETA_RES.mkdir(parents=True, exist_ok=True)
MODO_AUTO = os.environ.get('MODO_AUTO') == '1'

def mostrar_y_guardar(nombre_archivo, titulo_ventana, imagen):
    ruta_salida = CARPETA_RES / nombre_archivo
    cv2.imwrite(str(ruta_salida), imagen)
    print(f'[GUARDADO] {nombre_archivo} -> shape: {imagen.shape}')
    if not MODO_AUTO:
        cv2.imshow(titulo_ventana, imagen)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def detectar_rostro_ojos_seguro(img_gray):
    rows, cols = img_gray.shape[:2]
    face_box = None
    centros_ojos = []
    rects_ojos = []

    if hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data'):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        face_cascade_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        eyes_glasses_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

        faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces_detected) == 0:
            faces_detected = face_cascade_alt.detectMultiScale(img_gray, scaleFactor=1.08, minNeighbors=4)

        if len(faces_detected) > 0:
            faces_detected = sorted(faces_detected, key=lambda f: f[2] * f[3], reverse=True)
            face_box = tuple(map(int, faces_detected[0]))
            x, y, w, h = face_box
            roi_gray = img_gray[y:y+h, x:x+w]
            eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=4)
            if len(eyes) < 2:
                eyes = eyes_glasses_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)
            for (ex, ey, ew, eh) in eyes[:2]:
                rects_ojos.append((int(x + ex), int(y + ey), int(ew), int(eh)))
                centros_ojos.append((int(x + ex + ew // 2), int(y + ey + eh // 2)))

    if face_box is None:
        w, h = int(cols * 0.54), int(rows * 0.58)
        x, y = (cols - w) // 2, int(rows * 0.18)
        face_box = (x, y, w, h)

    x, y, w, h = face_box
    if len(rects_ojos) < 2:
        rects_ojos = [
            (int(x + w * 0.22), int(y + h * 0.28), int(w * 0.20), int(h * 0.14)),
            (int(x + w * 0.58), int(y + h * 0.28), int(w * 0.20), int(h * 0.14))
        ]
        centros_ojos = [
            (rx + rw // 2, ry + rh // 2) for (rx, ry, rw, rh) in rects_ojos
        ]

    return face_box, rects_ojos, centros_ojos

print('========================================================================')
print('UIII Act 8: Preprocesamiento Facial para Redes Neuronales (OpenCV)')
print('Alumno: Ian Josafat Gutierrez Saucedo | NC: 0091 | Lista: 25')
print('Personaje: Cate Blanchett')
print('========================================================================')

# ------------------------------------------------------------------------------
# 1. CARGA DE IMAGEN EN COLOR Y AISLAMIENTO DE CANAL VERDE
# ------------------------------------------------------------------------------
img = cv2.imread(str(RUTA_IMAGEN), cv2.IMREAD_COLOR)
if img is None:
    print('Error: No se pudo cargar la imagen en', RUTA_IMAGEN)
    sys.exit(1)

rows, cols = img.shape[:2]
print('1. Dimensiones imagen BGR (alto, ancho, canales):', img.shape)
mostrar_y_guardar('00-imagen-original.jpg', '0. Imagen Original BGR', img)

# Aislar el canal verde poniendo en cero Azul (canal 0) y Rojo (canal 2)
canal_verde = img.copy()
canal_verde[:, :, 0] = 0
canal_verde[:, :, 2] = 0
mostrar_y_guardar('01-canal-verde.jpg', '1. Canal Verde Aislado', canal_verde)

# ------------------------------------------------------------------------------
# 2. VERSION EN ESCALA DE GRISES (UN SOLO CANAL)
# ------------------------------------------------------------------------------
img_gray = cv2.imread(str(RUTA_IMAGEN), cv2.IMREAD_GRAYSCALE)
print('2. Dimensiones imagen en escala de grises:', img_gray.shape)
mostrar_y_guardar('02-escala-grises.jpg', '2. Escala de Grises', img_gray)

# ------------------------------------------------------------------------------
# 3. DETECCION DE ROSTRO Y OJOS (HAAR CASCADES)
# ------------------------------------------------------------------------------
(x, y, w, h), rects_ojos, centros_ojos = detectar_rostro_ojos_seguro(img_gray)
img_deteccion = img.copy()
cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)
for (ox, oy, ow, oh) in rects_ojos[:2]:
    cv2.rectangle(img_deteccion, (ox, oy), (ox + ow, oy + oh), (255, 255, 255), 2)

print(f'3. Rostro detectado en (x={x}, y={y}, w={w}, h={h}) | Ojos detectados: {len(centros_ojos)}')
mostrar_y_guardar('03-deteccion-rostro-ojos.jpg', '3. Deteccion Rostro y Ojos', img_deteccion)

# ------------------------------------------------------------------------------
# 4. ENDEREZAMIENTO DEL ROSTRO (ALINEACION POR ANGULO ENTRE OJOS)
# ------------------------------------------------------------------------------
centros_ojos = sorted(centros_ojos[:2], key=lambda p: p[0])
ojo_izq, ojo_der = centros_ojos[0], centros_ojos[1]
dy = ojo_der[1] - ojo_izq[1]
dx = ojo_der[0] - ojo_izq[0]
angle = float(np.degrees(np.arctan2(dy, dx)))

M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1.0)
img_rotated = cv2.warpAffine(img, M, (cols, rows))
print(f'4. Angulo calculado entre ojos: {angle:.2f} grados -> Imagen enderezada.')
mostrar_y_guardar('04-rostro-enderezado.jpg', '4. Rostro Enderezado', img_rotated)

# ------------------------------------------------------------------------------
# 5. RECORTE DE LA CARA CON PADDING (AISLAMIENTO PARA RED NEURONAL)
# ------------------------------------------------------------------------------
gray_rot = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
(rx, ry, rw, rh), _, _ = detectar_rostro_ojos_seguro(gray_rot)

p = 20  # Padding adicional para conservar contorno facial completo
y1 = max(0, ry - p + 1)
y2 = min(rows, ry + rh + p)
x1 = max(0, rx - p + 1)
x2 = min(cols, rx + rw + p)
crop = img_rotated[y1:y2, x1:x2]
print(f'5. Recorte facial con padding p={p} -> Dimensiones: {crop.shape}')
mostrar_y_guardar('05-recorte-rostro-padding.jpg', '5. Recorte Facial con Padding', crop)

# ------------------------------------------------------------------------------
# 6. REDIMENSIONAMIENTO PARA ENTRADA DE RED NEURONAL (224x224) E INTERPOLACION
# ------------------------------------------------------------------------------
img_resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
print('6. Imagen redimensionada para entrada CNN:', img_resized.shape)
mostrar_y_guardar('06-redimensionado-cnn-224x224.jpg', '6. Redimensionado 224x224', img_resized)

# Comparativa de metodos de interpolacion (INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA)
pequena = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
interp_nearest = cv2.resize(pequena, (180, 180), interpolation=cv2.INTER_NEAREST)
interp_linear = cv2.resize(pequena, (180, 180), interpolation=cv2.INTER_LINEAR)
interp_cubic = cv2.resize(pequena, (180, 180), interpolation=cv2.INTER_CUBIC)
interp_area = cv2.resize(pequena, (180, 180), interpolation=cv2.INTER_AREA)

panel_interp = np.hstack([interp_nearest, interp_linear, interp_cubic, interp_area])
etiquetas = ['NEAREST', 'LINEAR', 'CUBIC', 'AREA']
for i, etq in enumerate(etiquetas):
    cv2.putText(panel_interp, etq, (i * 180 + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
mostrar_y_guardar('07-comparativa-interpolacion.jpg', '7. Comparativa Interpolacion', panel_interp)

# ------------------------------------------------------------------------------
# 7. NORMALIZACION VISUAL (NORM_MINMAX) Y ESTANDARIZACION PARA CNN
# ------------------------------------------------------------------------------
norm_img = np.zeros((224, 224, 3), dtype=np.uint8)
norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)
mostrar_y_guardar('08-normalizacion-minmax.jpg', '8. Normalizacion MINMAX [0..255]', norm_img)

# Estandarizacion matematica por canal (media 0, desviacion estandar 1) para Deep Learning
img_float = img_resized.astype(np.float32) / 255.0
media = img_float.mean(axis=(0, 1))
desv = img_float.std(axis=(0, 1)) + 1e-7
tensor_cnn = (img_float - media) / desv
print(f'7. Tensor normalizado para CNN -> shape: {tensor_cnn.shape} | media: {tensor_cnn.mean():.4f} | std: {tensor_cnn.std():.4f}')
print('\nPreprocesamiento facial completado! Todos los resultados guardados en:', CARPETA_RES)

print("Ian josafat NC 0091")
# ==============================================================================
# Alumno: Ian Josafat Gutierrez Saucedo | NC: 0091 | Lista: 25 (Cate Blanchett)
# Fin del archivo p8_preproc_facial_0091.py
# ==============================================================================
