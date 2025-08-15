# Import packages.
import cv2
import subprocess as sp
import numpy as np
import tensorflow as tf
import time

# --- CONFIGURAÇÕES ---
myCamera_Link = "rtsp://admin:[SUA_SENHA]@192.168.100.96:554/onvif1"
myCamera_Height = 720
myCamera_Width = 1280
PATH_TO_MODEL = 'modelo_ia/ssd_mobilenet_v2_320x320_coco17_tpu-8/saved_model'

# --- CARREGANDO O MODELO DE IA ---
print("Carregando o modelo de Inteligência Artificial...")
start_time = time.time()
detect_fn = tf.saved_model.load(PATH_TO_MODEL)
end_time = time.time()
print(f"Modelo carregado em {end_time - start_time:.2f} segundos.")

# --- CONEXÃO COM A CÂMERA VIA FFMPEG (COM OTIMIZAÇÕES) ---
FFMPEG_BIN = "ffmpeg"
ffmpeg_cmd = [FFMPEG_BIN,
              '-rtsp_transport', 'udp',
              '-i', myCamera_Link,
              '-fflags', 'nobuffer',
              '-flags', 'low_delay',
              '-an',
              '-f', 'rawvideo',
              '-pix_fmt', 'bgr24',
              '-vcodec', 'rawvideo',
              'pipe:']

process = sp.Popen(ffmpeg_cmd, stdout=sp.PIPE, bufsize=10**8)
print("Conexão com a câmera estabelecida. Iniciando detecção...")

frame_count = 0
detections_salvas = []

while True:
    raw_frame = process.stdout.read(myCamera_Width * myCamera_Height * 3)
    if len(raw_frame) != (myCamera_Width * myCamera_Height * 3):
        print('Erro ao ler o frame!')
        break
    
    frame_count += 1
    frame = np.frombuffer(raw_frame, np.uint8).reshape((myCamera_Height, myCamera_Width, 3)).copy()

    if frame_count % 5 == 0:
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

            if classe_id in classes_de_interesse and classes_de_interesse[classe_id] == "cachorro" and score > 0.22:
                nome_classe = classes_de_interesse[classe_id]
                print(f"Frame {frame_count}: Objeto detectado: {nome_classe} (Confiança: {score:.2f})")
                
                box = detections['detection_boxes'][i]
                detections_salvas.append((box, nome_classe, score))
                
            if classe_id in classes_de_interesse and classes_de_interesse[classe_id] == "pessoa" and score > 0.65:
                nome_classe = classes_de_interesse[classe_id]
                print(f"Frame {frame_count}: Objeto detectado: {nome_classe} (Confiança: {score:.2f})")
                
                box = detections['detection_boxes'][i]
                detections_salvas.append((box, nome_classe, score))
    
    if detections_salvas:
        for box, nome_classe, score in detections_salvas:
            y_min, x_min, y_max, x_max = box
            (left, right, top, bottom) = (x_min * myCamera_Width, x_max * myCamera_Width,
                                          y_min * myCamera_Height, y_max * myCamera_Height)
            
            cv2.rectangle(frame, (int(left), int(top)), (int(right), int(bottom)), (0, 255, 0), 2)
            cv2.putText(frame, f"{nome_classe}: {int(score*100)}%", (int(left), int(top) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow('Detecção de Objetos', frame)
    
    k = cv2.waitKey(1)
    if k == 27: # ESC
        break

# Limpeza final.
process.stdout.close()
process.wait()
cv2.destroyAllWindows()