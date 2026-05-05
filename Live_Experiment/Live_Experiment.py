import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import serial
import threading
import time
import os
import csv
import joblib
import queue
import sys
from collections import deque, Counter
from scipy.signal import medfilt, savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from models.ESP_model import lstm_model

SERIAL_PORT = '/dev/ttyUSB0'
BAUD_RATE = 115200
COLLECTION_TIME_SEC = 60 * 1
MODEL_FILE = "lstm_live_full.keras"
SCALER_FILE = "lstm_scaler_full.pkl"
DATA_FILE = "csi_data_raw_FILTER_LIVE.pkl"
CSV_DIR = "CSV_Daten"

WINDOW_SIZE = 50
PLOT_EVERY_N = 2
PREDICTION_SMOOTH = 3
CONFIDENCE_THRESHOLD = 0.75

CLASS_NAMES = {
    0: "Empty",
    1: "Sitting",
    2: "Walking",
    3: "Standing"
}

if not os.path.exists(CSV_DIR):
    os.makedirs(CSV_DIR)


def hampel_filter_matrix(matrix, window_size=5, n_sigmas=3):
    df = pd.DataFrame(matrix)
    rolling_median = df.rolling(window=window_size, center=True).median()
    rolling_mad = (df - rolling_median).abs().rolling(window=window_size, center=True).median()

    outliers = np.abs(df - rolling_median) > (n_sigmas * 1.4826 * rolling_mad)
    df_clean = df.mask(outliers, rolling_median)
    df_clean = df_clean.bfill().ffill()
    return df_clean.values


class CSI_Live_Demo:
    def __init__(self):
        self.scaler = StandardScaler()
        self.lstm = None
        self.is_trained = False
        self.prediction_buffer = deque(maxlen=PREDICTION_SMOOTH)
        self.confidence_history = deque(maxlen=20)

    def save_model(self):
        if self.lstm is not None:
            self.lstm.model.save(MODEL_FILE)
            joblib.dump(self.scaler, SCALER_FILE)
            print(f"Modell gespeichert: {MODEL_FILE}")

    def load_model(self):
        if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
            try:
                self.scaler = joblib.load(SCALER_FILE)
                self.lstm = lstm_model(input_shape=(WINDOW_SIZE, 64), num_classes=len(CLASS_NAMES))
                self.lstm.model = load_model(MODEL_FILE)
                self.is_trained = True
                print(f"Modell geladen: {MODEL_FILE}")
                return True
            except Exception as e:
                print(f"Fehler beim Laden: {e}")
        return False

    def train(self, X_raw_windows, y):
        print(f"\nUrsprüngliche Daten: {len(X_raw_windows)} Fenster.")

        #reduce amount through slicing
        step = 2
        X_raw_np = np.array(X_raw_windows)[::step]
        y_np = np.array(y)[::step]

        print(f"Training nach Subsampling mit {len(X_raw_np)} (50x64) Fenstern...")

        X_train_3d = X_raw_np
        samples, timesteps, features = X_train_3d.shape

        X_flat = X_train_3d.reshape(-1, features)
        X_scaled_flat = self.scaler.fit_transform(X_flat)
        X_reshaped = X_scaled_flat.reshape(samples, timesteps, features)

        y_cat = to_categorical(y_np, num_classes=len(CLASS_NAMES))

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_reshaped, y_cat, test_size=0.2, stratify=y_np, random_state=42
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X_reshaped, y_cat, test_size=0.2, random_state=42
            )

        self.lstm = lstm_model(input_shape=(timesteps, features), num_classes=len(CLASS_NAMES))

        y_ints = np.argmax(y_train, axis=1)
        weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_ints), y=y_ints)
        cw_dict = dict(zip(np.unique(y_ints), weights))

        history = self.lstm.train(X_train, y_train, X_test, y_test, epochs=20, batch_size=128,class_weight=cw_dict)

        train_loss, train_acc = self.lstm.model.evaluate(X_train, y_train, verbose=0)
        test_loss, test_acc = self.lstm.model.evaluate(X_test, y_test, verbose=0)

        print(f"\nTraining Accuracy: {train_acc * 100:.2f}%")
        print(f"Test Accuracy: {test_acc * 100:.2f}%")

        gap = train_acc - test_acc
        if gap > 0.15:
            print(f"Warnung: Overfitting Gap {gap * 100:.1f}%")

        self.is_trained = True
        self.save_model()

        return history

    def predict_smooth(self, raw_window):
        if not self.is_trained:
            return None, 0.0, [0.0] * len(CLASS_NAMES)

        window_3d = np.array([raw_window])

        samples, timesteps, features = window_3d.shape
        window_flat = window_3d.reshape(-1, features)
        scaled_flat = self.scaler.transform(window_flat)
        lstm_input = scaled_flat.reshape(samples, timesteps, features)

        probs = self.lstm.model.predict(lstm_input, verbose=0)[0]
        pred = np.argmax(probs)
        prob = np.max(probs)

        self.prediction_buffer.append(pred)
        self.confidence_history.append(prob)

        if len(self.prediction_buffer) >= 3:
            smooth_pred = Counter(self.prediction_buffer).most_common(1)[0][0]
            avg_confidence = np.mean(list(self.confidence_history)[-5:])
            return smooth_pred, avg_confidence, probs

        return pred, prob, probs


class CSIReader:
    def __init__(self):
        self.latest_complex = None
        self.running = True
        self.window_buffer = deque(maxlen=WINDOW_SIZE)
        self.feature_queue = queue.Queue(maxsize=10)

        self.training_raw_windows = []
        self.training_labels = []

        self.collection_target = None
        self.collection_start_time = 0

        self.session_raw_frames = []
        self.session_counter = {k: 1 for k in CLASS_NAMES.keys()}

        self.packet_count = 0
        self.last_packet_time = time.time()

    def get_packet_rate(self):
        current_time = time.time()
        elapsed = current_time - self.last_packet_time
        if elapsed > 0:
            rate = 1.0 / elapsed
            self.last_packet_time = current_time
            return rate
        return 0

    def get_features_for_plot(self, data_chunk):
        feat_mean = np.mean(data_chunk, axis=0)
        feat_std = np.std(data_chunk, axis=0)
        feat_diff = np.mean(np.abs(np.diff(data_chunk, axis=0)), axis=0)
        return np.hstack([feat_mean, feat_std * 5, feat_diff * 10])

    def save_csv_recording(self, label_id):
        frames_to_save = self.session_raw_frames
        self.session_raw_frames = []

        if not frames_to_save:
            return

        class_prefix = CLASS_NAMES.get(label_id, "Unknown")

        while True:
            count = self.session_counter[label_id]
            filename = f"{class_prefix}_Amp_{count}.csv"
            filepath = os.path.join(CSV_DIR, filename)
            if not os.path.exists(filepath):
                break
            self.session_counter[label_id] += 1

        self.session_counter[label_id] += 1

        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            num_subcarriers = len(frames_to_save[0])
            header = [f"Subcarrier_{i + 1}" for i in range(num_subcarriers)]
            writer.writerow(header)

            for frame in frames_to_save:
                writer.writerow(np.round(frame, 4).tolist())

        print(f"\n[CSV] {len(frames_to_save)} Frames gespeichert: {filepath}")

    def save_data(self):
        if len(self.training_raw_windows) > 0:
            joblib.dump({'X': self.training_raw_windows, 'y': self.training_labels}, DATA_FILE)
            print(f"[PKL] {len(self.training_raw_windows)} Fenster gespeichert")

    def load_data(self):
        if os.path.exists(DATA_FILE):
            try:
                raw = joblib.load(DATA_FILE)
                self.training_raw_windows = list(raw['X'])
                self.training_labels = list(raw['y'])
                print(f"Daten geladen: {len(self.training_raw_windows)} Fenster")
                return True
            except Exception as e:
                print(f"Fehler beim Laden: {e}")
        return False

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
            ser.reset_input_buffer()
            print(f"Serial Port geöffnet: {SERIAL_PORT}")
        except Exception as e:
            print(f"Serial Fehler: {e}")
            return

        while self.running:
            try:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if "CSI_DATA" in line and "[" in line:
                    content = line.split("[")[1].split("]")[0]
                    raw = np.fromstring(content, dtype=int, sep=' ')

                    if len(raw) >= 128:
                        self.packet_count += 1

                        c_frame = raw[0:128:2] + 1j * raw[1:128:2]
                        self.latest_complex = c_frame
                        amp = np.abs(c_frame)
                        amp_clean = medfilt(amp, 5)

                        self.window_buffer.append(amp_clean)

                        if self.collection_target is not None:
                            self.session_raw_frames.append(amp)

                        if len(self.window_buffer) == WINDOW_SIZE:
                            current_window = np.array(self.window_buffer)

                            current_window = hampel_filter_matrix(current_window, window_size=5, n_sigmas=3)

                            try:
                                current_window = savgol_filter(current_window, window_length=11, polyorder=3, axis=0)
                            except ValueError:
                                pass

                            if self.collection_target is not None:
                                self.training_raw_windows.append(current_window)
                                self.training_labels.append(self.collection_target)

                            plot_features = self.get_features_for_plot(current_window)
                            try:
                                self.feature_queue.put_nowait((current_window, plot_features))
                            except queue.Full:
                                try:
                                    self.feature_queue.get_nowait()
                                    self.feature_queue.put_nowait((current_window, plot_features))
                                except:
                                    pass
            except Exception as e:
                continue


def main():
    reader = CSIReader()
    reader.start()
    reader.load_data()

    demo = CSI_Live_Demo()
    demo.load_model()

    print("\n" + "=" * 60)
    print("  CSI BEWEGUNGSERKENNUNG - LIVE DEMO (FULL 50x64)")
    print("=" * 60)
    for key, name in CLASS_NAMES.items():
        print(f"[{key}] -> {name.upper()} aufnehmen      ({COLLECTION_TIME_SEC}s)")
    print(f"[T] -> Training starten")
    print(f"[D] -> Reset")
    print("=" * 60 + "\n")

    plt.ion()
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.3)

    ax_amp = fig.add_subplot(gs[0, :])
    ax_var = fig.add_subplot(gs[1, :])
    ax_prob = fig.add_subplot(gs[2, :])
    ax_conf = fig.add_subplot(gs[3, 0])
    ax_rate = fig.add_subplot(gs[3, 1])

    line_amp, = ax_amp.plot(np.zeros(64), 'b-', linewidth=1.5)
    ax_amp.set_title("Amplitude (Durchschnitt)", fontsize=11, weight='bold')
    ax_amp.set_ylim(0, 25)
    ax_amp.set_xlim(0, 63)
    ax_amp.grid(True, alpha=0.2)
    ax_amp.set_ylabel('Amplitude')

    line_var, = ax_var.plot(np.zeros(64), 'r-', linewidth=1.5)
    ax_var.set_title("Standardabweichung", fontsize=11, weight='bold')
    ax_var.set_ylim(0, 3)
    ax_var.set_xlim(0, 63)
    ax_var.grid(True, alpha=0.2)
    ax_var.set_ylabel('Std')

    bars = ax_prob.bar(CLASS_NAMES.values(), [0] * len(CLASS_NAMES), color='gray', alpha=0.7)
    ax_prob.set_ylim(0, 1.0)
    ax_prob.set_title("Prediction", fontsize=11, weight='bold')
    ax_prob.axhline(y=CONFIDENCE_THRESHOLD, color='orange', linestyle='--', linewidth=1, alpha=0.5)
    ax_prob.grid(True, alpha=0.2, axis='y')
    ax_prob.set_ylabel('Probability')

    confidence_vals = deque(maxlen=50)
    line_conf, = ax_conf.plot([], [], 'g-', linewidth=2)
    ax_conf.set_title("Confidence History", fontsize=10, weight='bold')
    ax_conf.set_ylim(0, 1.0)
    ax_conf.set_xlim(0, 50)
    ax_conf.grid(True, alpha=0.2)
    ax_conf.set_ylabel('Confidence')
    ax_conf.set_xlabel('Time')

    packet_rates = deque(maxlen=50)
    line_rate, = ax_rate.plot([], [], 'b-', linewidth=2)
    ax_rate.set_title("Packet Rate", fontsize=10, weight='bold')
    ax_rate.set_ylim(0, 20)
    ax_rate.set_xlim(0, 50)
    ax_rate.grid(True, alpha=0.2)
    ax_rate.set_ylabel('Packets/s')
    ax_rate.set_xlabel('Time')

    state_text = fig.text(0.5, 0.97, "BEREIT", ha="center", fontsize=13, weight="bold",
                          bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

    if demo.is_trained:
        state_text.set_text("Modell aktiv")
        state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))
    else:
        state_text.set_text("Bitte trainieren [T]")
        state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

    training_requested = False
    countdown_active = False
    countdown_start = 0
    pending_target = None

    def on_key(event):
        nonlocal training_requested, countdown_active, countdown_start, pending_target

        if event.key in [str(k) for k in
                         CLASS_NAMES.keys()] and reader.collection_target is None and not countdown_active:
            label = int(event.key)
            if label in CLASS_NAMES:
                countdown_active = True
                countdown_start = time.time()
                pending_target = label
                print(f"\nCountdown für {CLASS_NAMES[label]} gestartet...")

        elif event.key == 't':
            training_requested = True

        elif event.key == 'delete' or event.key == 'd':
            reader.training_raw_windows = []
            reader.training_labels = []
            reader.session_counter = {k: 1 for k in CLASS_NAMES.keys()}

            for f in [DATA_FILE, MODEL_FILE, SCALER_FILE]:
                if os.path.exists(f):
                    os.remove(f)

            demo.is_trained = False
            demo.prediction_buffer.clear()
            demo.confidence_history.clear()
            state_text.set_text("RESET")
            state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
            print("\nReset erfolgreich")

    fig.canvas.mpl_connect('key_press_event', on_key)

    plot_counter = 0
    update_interval = 0.05
    last_rate_update = time.time()

    while True:
        if countdown_active:
            elapsed_cd = time.time() - countdown_start
            remaining_cd = 3 - int(elapsed_cd)
            if remaining_cd > 0:
                state_text.set_text(f"Start in {remaining_cd}s...")
                state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8))
                plt.pause(0.1)
                continue
            else:
                countdown_active = False
                reader.collection_start_time = time.time()
                reader.collection_target = pending_target
                reader.window_buffer.clear()
                reader.session_raw_frames.clear()
                print(f"Aufnahme: {CLASS_NAMES[pending_target]}")

        if training_requested:
            training_requested = False
            if len(reader.training_raw_windows) > 0:
                state_text.set_text("TRAINING...")
                state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='orange', alpha=0.8))
                plt.pause(0.1)

                reader.save_data()

                try:
                    demo.train(np.array(reader.training_raw_windows), np.array(reader.training_labels))
                    state_text.set_text("Modell aktiv")
                    state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))
                except Exception as e:
                    print(f"\nTraining Fehler: {e}")
                    state_text.set_text("Training fehlgeschlagen")
                    state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='salmon', alpha=0.8))

                while not reader.feature_queue.empty():
                    reader.feature_queue.get()
            else:
                print("\nKeine Daten zum Trainieren")

        if reader.collection_target is not None:
            elapsed = time.time() - reader.collection_start_time
            if elapsed >= COLLECTION_TIME_SEC:
                current_target = reader.collection_target
                reader.collection_target = None
                reader.window_buffer.clear()

                reader.save_csv_recording(current_target)
                reader.save_data()

        if time.time() - last_rate_update > 0.1:
            rate = reader.get_packet_rate()
            if rate > 0:
                packet_rates.append(rate)
            last_rate_update = time.time()

        try:
            raw_window, plot_features = reader.feature_queue.get_nowait()

            mean_data = plot_features[:64]
            std_data = plot_features[64:128] / 5

            plot_counter += 1
            if plot_counter >= PLOT_EVERY_N:
                plot_counter = 0

                line_amp.set_ydata(mean_data)
                max_amp = np.max(mean_data)
                if max_amp > ax_amp.get_ylim()[1] * 0.8:
                    ax_amp.set_ylim(0, max_amp * 1.2)

                line_var.set_ydata(std_data)
                max_std = np.max(std_data)
                if max_std > ax_var.get_ylim()[1] * 0.8:
                    ax_var.set_ylim(0, max_std * 1.3)

                if len(confidence_vals) > 0:
                    line_conf.set_data(range(len(confidence_vals)), list(confidence_vals))

                if len(packet_rates) > 0:
                    line_rate.set_data(range(len(packet_rates)), list(packet_rates))

            if demo.is_trained and reader.collection_target is None and not countdown_active:
                pred, conf, probs = demo.predict_smooth(raw_window)

                if pred is not None:
                    confidence_vals.append(conf)

                    if plot_counter == 0:
                        for bar, p in zip(bars, probs):
                            bar.set_height(p)
                            if p == np.max(probs) and p > CONFIDENCE_THRESHOLD:
                                bar.set_color('green')
                            elif p > CONFIDENCE_THRESHOLD:
                                bar.set_color('orange')
                            else:
                                bar.set_color('gray')

                    if conf > CONFIDENCE_THRESHOLD:
                        state_text.set_text(f"{CLASS_NAMES[pred]} ({conf * 100:.0f}%)")
                        if conf > 0.8:
                            state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))
                        else:
                            state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))
                        update_interval = 0.03
                    else:
                        state_text.set_text(f"Unsicher ({conf * 100:.0f}%)")
                        state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))
                        update_interval = 0.08

            if reader.collection_target is not None:
                lbl = CLASS_NAMES[reader.collection_target]
                elapsed = time.time() - reader.collection_start_time
                remaining = max(0, int(COLLECTION_TIME_SEC - elapsed))
                count = sum(1 for l in reader.training_labels if l == reader.collection_target)
                state_text.set_text(f"Aufnahme: {lbl} ({remaining}s, {count} Fenster)")
                state_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='orange', alpha=0.8))

        except queue.Empty:
            pass

        if plot_counter == 0:
            plt.pause(update_interval)
        else:
            time.sleep(0.01)


if __name__ == "__main__":
    main()