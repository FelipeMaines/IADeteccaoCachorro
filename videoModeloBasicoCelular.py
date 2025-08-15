# Import packages.
import cv2
import numpy as np
import tensorflow as tf
import time

# <<< MODIFICADO: Forçar CPU é opcional, mas recomendado para consistência nos testes.
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# --- CONFIGURAÇÕES ---

# <<< MODIFICADO: Substitua pela URL que aparece no app IP Webcam.
# Adicione "/video" no final para pegar o stream de vídeo direto.
PHONE_CAMERA_URL = "http://192.168.100.76:8080/video" 

# <<< MODIFICADO: Ajuste estes valores para a resolução que você configurou no app.
# Comece com 1280x720, que é um padrão comum.
FRAME_HEIGHT = 1080
FRAME_WIDTH = 1920

PATH_TO_MODEL = 'C:\\Users\\felip\\OneDrive\\Documentos\\Uniplac\\7 Semestre\\SistemasDistribuidos\\Socket\\modelo_ia\\ssd_mobilenet_v2_320x320_coco17_tpu-8\\saved_model'
DETECTION_INTERVAL = 3 # Intervalo de 3 segundos para testes, ajuste se necessário.

# --- CARREGANDO O MODELO DE IA ---
print("Carregando o modelo de Inteligência Artificial...")
detect_fn = tf.saved_model.load(PATH_TO_MODEL)
print("Modelo carregado.")

# --- CONEXÃO COM A CÂMERA ---

# <<< MODIFICADO: Usando cv2.VideoCapture diretamente, muito mais simples!
print(f"Tentando conectar à câmera do celular em {PHONE_CAMERA_URL}...")
cap = cv2.VideoCapture(PHONE_CAMERA_URL)
if not cap.isOpened():
    print("Falha ao conectar. Verifique o endereço IP e se o servidor no celular está ativo.")
    exit()

print("Conexão estabelecida. Iniciando detecção...")

last_detection_time = 0
detections_salvas = []

while True:
    # <<< MODIFICADO: Lendo o frame diretamente do objeto de captura.
    ret, frame = cap.read()
    if not ret:
        print("Erro ao ler o frame da câmera do celular.")
        break
    
    # Se a imagem do celular vier deitada, podemos rotacionar aqui.
    # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) # Exemplo para girar 90 graus

    current_time = time.time()
    if (current_time - last_detection_time) > DETECTION_INTERVAL:
        print(f"[{time.strftime('%H:%M:%S')}] Ativando detecção de IA...")
        last_detection_time = current_time
        
        detections_salvas = []
        input_tensor = tf.convert_to_tensor(frame)
        input_tensor = input_tensor[tf.newaxis, ...]
        detections = detect_fn(input_tensor)
        num_detections = int(detections.pop('num_detections'))
        detections = {key: value[0, :num_detections].numpy() for key, value in detections.items()}
        detections['detection_classes'] = detections['detection_classes'].astype(np.int64)
        classes_de_interesse = {18: "cachorro", 1: "pessoa"} 

        for i in range(num_detections):
            classe_id = detections['detection_classes'][i]
            score = detections['detection_scores'][i]
            
            if classe_id in classes_de_interesse and score > 0.5: # Usando score 0.5 para testes
                nome_classe = classes_de_interesse[classe_id]
                print(f"Objeto detectado ({nome_classe}) com confiança de {score:.2f}")
                box = detections['detection_boxes'][i]
                detections_salvas.append((box, nome_classe, score))

    if detections_salvas:
        for box, nome_classe, score in detections_salvas:
            # Precisamos pegar a altura e largura do frame atual para desenhar corretamente
            h, w, _ = frame.shape
            y_min, x_min, y_max, x_max = box
            (left, right, top, bottom) = (x_min * w, x_max * w, y_min * h, y_max * h)
            cv2.rectangle(frame, (int(left), int(top)), (int(right), int(bottom)), (0, 255, 0), 2)
            cv2.putText(frame, f"{nome_classe}: {int(score*100)}%", (int(left), int(top) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow('Detecção de Objetos - Câmera do Celular', frame)
    
    k = cv2.waitKey(1)
    if k == 27: # ESC
        break

# Limpeza final.
cap.release()
cv2.destroyAllWindows()