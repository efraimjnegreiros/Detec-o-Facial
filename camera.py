import cv2
import mediapipe as mp
import pyautogui
import time

# Inicializa a webcam
webcam = cv2.VideoCapture(0)

solucao_reconhecimento_rosto = mp.solutions.face_detection
reconhecedor_rostos = solucao_reconhecimento_rosto.FaceDetection()
desenho = mp.solutions.drawing_utils

frame_width = int(webcam.get(cv2.CAP_PROP_FRAME_WIDTH))

# Para evitar múltiplos prints/teclas seguidos
cooldown = 0.5  # segundos
last_action_time = 0

# Guarda a posição horizontal anterior
x_center_prev = None

while True:
    verificador, frame = webcam.read()
    if not verificador:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    lista_rostos = reconhecedor_rostos.process(frame_rgb)

    if lista_rostos.detections:
        for rosto in lista_rostos.detections:
            desenho.draw_detection(frame, rosto)

            bbox = rosto.location_data.relative_bounding_box
            x_center = int((bbox.xmin + bbox.width / 2) * frame_width)

            # Calcula variação em relação ao frame anterior
            if x_center_prev is not None:
                delta_x = x_center - x_center_prev
            else:
                delta_x = 0

            x_center_prev = x_center  # atualiza posição anterior

            # Checa se passou o cooldown
            current_time = time.time()
            if current_time - last_action_time > cooldown:
                if delta_x > 5:  # movimento para a direita
                    pyautogui.press("a")
                    print(f"Cliquei 'a' | variação: {delta_x} px")
                    last_action_time = current_time
                elif delta_x < -5:  # movimento para a esquerda
                    pyautogui.press("b")
                    print(f"Cliquei 'b' | variação: {delta_x} px")
                    last_action_time = current_time

    cv2.imshow("Rostos na Webcam", frame)

    if cv2.waitKey(5) & 0xFF == 27:  # ESC para sair
        break

webcam.release()
cv2.destroyAllWindows()
