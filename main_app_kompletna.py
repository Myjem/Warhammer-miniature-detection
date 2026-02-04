
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import time


MODEL_PATH = 'runs/detect/moj_model_inzynierskiv4/weights/best.pt'
CAMERA_INDEX = 0

GRID_COLS = 12
GRID_ROWS = 12

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
BOARD_DISPLAY_SIZE = 600

CLASS_COLORS = {
    'infernus': (0, 0, 255),
    'leaper': (0, 255, 0),
    'psychophage': (255, 0, 0),
    'termagant': (0, 255, 255),
    'terminator': (255, 0, 255),
    'winged': (255, 165, 0),
}

CONFIDENCE_THRESHOLD = 0.5


class SimpleTracker:
    
    def __init__(self, max_disappeared=10, max_distance=100):
        self.next_object_id = 0
        self.objects = {}  # {id: (cx, cy, class_name)}
        self.disappeared = defaultdict(int)
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.tracks = defaultdict(list)
    
    def update(self, detections):
        if len(detections) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]
            return self.objects

        if len(self.objects) == 0:
            for det in detections:
                self._register(det)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = [self.objects[oid][:2] for oid in object_ids]

        detection_centroids = [(d[0], d[1]) for d in detections]
        

        used_detections = set()
        used_objects = set()

        matches = []
        for i, (ox, oy) in enumerate(object_centroids):
            min_dist = float('inf')
            min_j = -1
            for j, (dx, dy) in enumerate(detection_centroids):
                if j in used_detections:
                    continue
                dist = np.sqrt((ox - dx)**2 + (oy - dy)**2)
                if dist < min_dist and dist < self.max_distance:
                    min_dist = dist
                    min_j = j
            
            if min_j != -1:
                matches.append((i, min_j, min_dist))

        matches.sort(key=lambda x: x[2])
        
        for i, j, _ in matches:
            if i in used_objects or j in used_detections:
                continue
            
            obj_id = object_ids[i]
            self.objects[obj_id] = detections[j]
            self.tracks[obj_id].append(detections[j][:2])
            self.disappeared[obj_id] = 0
            used_objects.add(i)
            used_detections.add(j)

        for i, obj_id in enumerate(object_ids):
            if i not in used_objects:
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]
                    if obj_id in self.tracks:
                        del self.tracks[obj_id]

        for j, det in enumerate(detections):
            if j not in used_detections:
                self._register(det)
        
        return self.objects
    
    def _register(self, detection):
        self.objects[self.next_object_id] = detection
        self.tracks[self.next_object_id].append(detection[:2])
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1


class WargameVisionSystem:
    def __init__(self):
        print(f"Wczytywanie modelu: {MODEL_PATH}...")
        try:
            self.model = YOLO(MODEL_PATH)
            print("Model wczytany pomyślnie")
        except Exception as e:
            print(f"BŁĄD: Nie można wczytać modelu: {e}")
            raise

        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        
        if not self.cap.isOpened():
            raise RuntimeError("Nie można otworzyć kamery")

        self.board_corners = []
        self.calibrated = False
        self.perspective_matrix = None

        self.tracker = SimpleTracker(max_disappeared=15, max_distance=150)

        self.calibration_mode = True
        self.show_grid = True
        self.show_tracking = True

        self.fps_time = time.time()
        self.fps = 0
        self.frame_count = 0
        
        print("\n" + "=" * 50)
        print("INSTRUKCJA KALIBRACJI:")
        print("=" * 50)
        print("1. Kliknij 4 ROGI planszy w kolejności:")
        print("   - Lewy górny")
        print("   - Prawy górny")
        print("   - Prawy dolny")
        print("   - Lewy dolny")
        print("2. Po kalibracji system zacznie mapować pozycje")
        print("\nKlawisze:")
        print("  'r' - Reset kalibracji")
        print("  'g' - Pokaż/ukryj siatkę")
        print("  't' - Pokaż/ukryj śledzenie")
        print("  'q' - Wyjście")
        print("=" * 50)
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.calibration_mode:
            if len(self.board_corners) < 4:
                self.board_corners.append((x, y))
                print(f"Punkt {len(self.board_corners)}/4: ({x}, {y})")
                
                if len(self.board_corners) == 4:
                    self._calculate_perspective()
    
    def _calculate_perspective(self):
        src_points = np.float32(self.board_corners)

        dst_points = np.float32([
            [0, 0],
            [BOARD_DISPLAY_SIZE, 0],
            [BOARD_DISPLAY_SIZE, BOARD_DISPLAY_SIZE],
            [0, BOARD_DISPLAY_SIZE]
        ])
        
        self.perspective_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        self.calibrated = True
        self.calibration_mode = False
        print("\nKalibracja zakończona System gotowy do działania.")
    
    def transform_point(self, x, y):
        if not self.calibrated:
            return None
        
        point = np.float32([[x, y]])
        transformed = cv2.perspectiveTransform(point.reshape(-1, 1, 2), self.perspective_matrix)
        return transformed[0][0]
    
    def get_grid_position(self, x, y):
        transformed = self.transform_point(x, y)
        if transformed is None:
            return None
        
        tx, ty = transformed

        if 0 <= tx <= BOARD_DISPLAY_SIZE and 0 <= ty <= BOARD_DISPLAY_SIZE:
            col = int(tx / BOARD_DISPLAY_SIZE * GRID_COLS)
            row = int(ty / BOARD_DISPLAY_SIZE * GRID_ROWS)
            col = min(col, GRID_COLS - 1)
            row = min(row, GRID_ROWS - 1)
            return (col, row)
        return None
    
    def draw_digital_board(self, detections_with_grid):
        board = np.ones((BOARD_DISPLAY_SIZE, BOARD_DISPLAY_SIZE, 3), dtype=np.uint8) * 240
        
        cell_width = BOARD_DISPLAY_SIZE // GRID_COLS
        cell_height = BOARD_DISPLAY_SIZE // GRID_ROWS

        for i in range(GRID_COLS + 1):
            x = i * cell_width
            cv2.line(board, (x, 0), (x, BOARD_DISPLAY_SIZE), (200, 200, 200), 1)
        
        for i in range(GRID_ROWS + 1):
            y = i * cell_height
            cv2.line(board, (0, y), (BOARD_DISPLAY_SIZE, y), (200, 200, 200), 1)

        for i in range(GRID_COLS):
            label = chr(ord('A') + i)
            x = i * cell_width + cell_width // 2 - 5
            cv2.putText(board, label, (x, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

        for i in range(GRID_ROWS):
            label = str(i + 1)
            y = i * cell_height + cell_height // 2 + 5
            cv2.putText(board, label, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

        for obj_id, class_name, grid_pos, confidence in detections_with_grid:
            if grid_pos is None:
                continue
            
            col, row = grid_pos
            color = CLASS_COLORS.get(class_name, (128, 128, 128))

            cx = col * cell_width + cell_width // 2
            cy = row * cell_height + cell_height // 2

            cv2.circle(board, (cx, cy), cell_width // 3, color, -1)
            cv2.circle(board, (cx, cy), cell_width // 3, (0, 0, 0), 2)

            if self.show_tracking:
                cv2.putText(board, f"#{obj_id}", (cx - 10, cy + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            label = class_name[:3].upper()
            cv2.putText(board, label, (cx - 12, cy - cell_height // 3 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)

        cv2.putText(board, "CYFROWA PLANSZA", (BOARD_DISPLAY_SIZE // 2 - 80, BOARD_DISPLAY_SIZE - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return board
    
    def run(self):
        cv2.namedWindow("Kamera - System Wizyjny")
        cv2.setMouseCallback("Kamera - System Wizyjny", self.mouse_callback)
        
        while True:
            success, frame = self.cap.read()
            if not success:
                break

            self.frame_count += 1
            if time.time() - self.fps_time >= 1.0:
                self.fps = self.frame_count
                self.frame_count = 0
                self.fps_time = time.time()

            if self.calibration_mode:
                cv2.putText(frame, "TRYB KALIBRACJI - Kliknij 4 rogi planszy",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                corner_names = ["Lewy-Gorny", "Prawy-Gorny", "Prawy-Dolny", "Lewy-Dolny"]
                if len(self.board_corners) < 4:
                    cv2.putText(frame, f"Nastepny: {corner_names[len(self.board_corners)]}",
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                for i, corner in enumerate(self.board_corners):
                    cv2.circle(frame, corner, 8, (0, 255, 0), -1)
                    cv2.putText(frame, str(i + 1), (corner[0] + 10, corner[1]),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if len(self.board_corners) > 1:
                    for i in range(len(self.board_corners) - 1):
                        cv2.line(frame, self.board_corners[i], self.board_corners[i + 1], (0, 255, 0), 2)
                    if len(self.board_corners) == 4:
                        cv2.line(frame, self.board_corners[3], self.board_corners[0], (0, 255, 0), 2)
                
                cv2.imshow("Kamera - System Wizyjny", frame)

            else:
                results = self.model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
                annotated_frame = results[0].plot()

                detections = []
                detections_with_grid = []
                
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = self.model.names[class_id]

                        center_x = int((x1 + x2) / 2)
                        center_y = int(y2)
                        
                        detections.append((center_x, center_y, class_name))

                        grid_pos = self.get_grid_position(center_x, center_y)

                        cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 255, 0), -1)

                        if grid_pos:
                            grid_label = f"{chr(ord('A') + grid_pos[0])}{grid_pos[1] + 1}"
                            cv2.putText(annotated_frame, grid_label, (center_x, center_y + 20),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                tracked_objects = self.tracker.update(detections)

                for obj_id, (cx, cy, class_name) in tracked_objects.items():
                    grid_pos = self.get_grid_position(cx, cy)
                    detections_with_grid.append((obj_id, class_name, grid_pos, 1.0))

                    if self.show_tracking:
                        cv2.putText(annotated_frame, f"ID:{obj_id}", (int(cx) - 20, int(cy) - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                if self.show_grid and self.calibrated:
                    self._draw_grid_overlay(annotated_frame)

                cv2.putText(annotated_frame, f"FPS: {self.fps}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Wykryto: {len(tracked_objects)} figurek", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(annotated_frame, "Klawisze: R-reset, G-siatka, T-tracking, Q-wyjscie", 
                           (10, CAMERA_HEIGHT - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                cv2.imshow("Kamera - System Wizyjny", annotated_frame)

                digital_board = self.draw_digital_board(detections_with_grid)
                cv2.imshow("Cyfrowa Plansza", digital_board)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.board_corners = []
                self.calibrated = False
                self.calibration_mode = True
                self.tracker = SimpleTracker()
                print("Reset kalibracji")
            elif key == ord('g'):
                self.show_grid = not self.show_grid
            elif key == ord('t'):
                self.show_tracking = not self.show_tracking

        self.cap.release()
        cv2.destroyAllWindows()
    
    def _draw_grid_overlay(self, frame):
        if not self.calibrated:
            return

        inv_matrix = cv2.invert(self.perspective_matrix)[1]
        
        cell_width = BOARD_DISPLAY_SIZE // GRID_COLS
        cell_height = BOARD_DISPLAY_SIZE // GRID_ROWS

        for i in range(GRID_COLS + 1):
            x = i * cell_width
            pt1 = cv2.perspectiveTransform(np.float32([[[x, 0]]]), inv_matrix)[0][0]
            pt2 = cv2.perspectiveTransform(np.float32([[[x, BOARD_DISPLAY_SIZE]]]), inv_matrix)[0][0]
            cv2.line(frame, tuple(pt1.astype(int)), tuple(pt2.astype(int)), (255, 255, 0), 1)

        for i in range(GRID_ROWS + 1):
            y = i * cell_height
            pt1 = cv2.perspectiveTransform(np.float32([[[0, y]]]), inv_matrix)[0][0]
            pt2 = cv2.perspectiveTransform(np.float32([[[BOARD_DISPLAY_SIZE, y]]]), inv_matrix)[0][0]
            cv2.line(frame, tuple(pt1.astype(int)), tuple(pt2.astype(int)), (255, 255, 0), 1)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("SYSTEM WIZYJNY DO GIER BITEWNYCH")
    print("Praca Inżynierska - Wiktor Siepka")
    print("=" * 60 + "\n")
    
    try:
        system = WargameVisionSystem()
        system.run()
    except Exception as e:
        print(f"\nBŁĄD: {e}")
