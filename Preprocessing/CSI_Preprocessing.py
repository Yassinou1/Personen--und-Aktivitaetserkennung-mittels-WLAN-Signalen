import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


class CSI_Preprocessing:
    def __init__(self, data_folder=None, label_map = None):
        self.data_folder = data_folder
        self.label_encoder = LabelEncoder()
        self.one_hot_encoder = OneHotEncoder(sparse_output=False)
        self.scaler = StandardScaler()

        if label_map is None:
            raise ValueError("Kein 'label_map' Dictionary übergeben!")
        self.label_map = label_map

    def _augment_data(self, data):
        augmented = data.copy()

        #1. Magnitude Scaling (0.9 - 1.1)
        if np.random.random() < 0.5:
            scale_factor = np.random.uniform(0.9, 1.1)
            augmented = augmented * scale_factor

        #2. Gaussian Noise
        if np.random.random() < 0.5:
            noise_factor = 0.01
            noise = np.random.normal(0, noise_factor, augmented.shape)
            augmented = augmented + noise

        #3. Time Shifting
        if np.random.random() < 0.3:
            shift = np.random.randint(-10, 10)
            augmented = np.roll(augmented, shift, axis=0)

        return augmented.astype(np.float32)

    def load_data(self, file_path, fixed_length):

        try:
            df = pd.read_csv(file_path, dtype=np.float32)
            df.fillna(0, inplace=True)

            data = df.select_dtypes(include=[np.number]).values

            #Auf fixed_length bringen falls session fehler
            if len(data) >= fixed_length:
                data = data[:fixed_length]
            else:
                padding = np.zeros((fixed_length - len(data), data.shape[1]), dtype=np.float32)
                data = np.vstack([data, padding])

            return data

        except Exception as e:
            print(f"Fehler beim Laden von {file_path}: {e}")
            return None

    def scale_3d_data(self, X_train, X_test=None):
        """
        Skaliert 3D-Daten ->Samples, Timesteps, Features
        """
        N, T, F = X_train.shape
        X_train_2d = X_train.reshape(N * T, F)

        #Fit und Transform für Train
        self.scaler.fit(X_train_2d)
        X_train_scaled = self.scaler.transform(X_train_2d).reshape(N, T, F)
        X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0)

        if X_test is not None:
            N_test, T_test, F_test = X_test.shape
            X_test_2d = X_test.reshape(N_test * T_test, F_test)
            X_test_scaled = self.scaler.transform(X_test_2d).reshape(N_test, T_test, F_test)
            X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0)
            return X_train_scaled, X_test_scaled

        return X_train_scaled

    def prepare_data(self, fixed_length=500, test_size=0.2, use_augmentation=False,
                     augmentation_factor=2):
        """Bereitet die Daten für Standard-Training vor mit Train-Test Split"""
        if not self.data_folder or not os.path.exists(self.data_folder):
            print("Kein gültiger data_folder gesetzt!")
            return None, None, None, None, None

        files = []
        for f in os.listdir(self.data_folder):
            if f.endswith(".csv"):
                files.append(f)
        if not files:
            return None, None, None, None, None

        known_labels = sorted(list(self.label_map.values()))
        self.label_encoder.fit(known_labels)
        self.one_hot_encoder.fit(self.label_encoder.transform(known_labels).reshape(-1, 1))

        all_Xs, all_ys = [], []

        for filename in files:
            label_str = "Unknown"
            for key, val in self.label_map.items():
                if key in filename:
                    label_str = val
                    break
            if label_str == "Unknown":
                continue

            data = self.load_data(os.path.join(self.data_folder, filename), fixed_length)
            if data is not None:
                all_Xs.append(data)
                all_ys.append(label_str)

        X_all = np.array(all_Xs, dtype=np.float32)
        y_int = self.label_encoder.transform(all_ys)
        y_final = self.one_hot_encoder.transform(y_int.reshape(-1, 1))

        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_final, test_size=test_size, random_state=42, shuffle=True, stratify=y_int
        )

        if use_augmentation and augmentation_factor > 0:
            augmented_X, augmented_y = [], []
            for i in range(len(X_train)):
                augmented_X.append(X_train[i])
                augmented_y.append(y_train[i])
                for _ in range(augmentation_factor - 1):
                    augmented_X.append(self._augment_data(X_train[i]))
                    augmented_y.append(y_train[i])

            X_train = np.array(augmented_X, dtype=np.float32)
            y_train = np.array(augmented_y, dtype=np.float32)

        X_train, X_test = self.scale_3d_data(X_train, X_test)

        return X_train, X_test, y_train, y_test, self.label_encoder

    def prepare_data_for_kfold(self, fixed_length=500):

        if not self.data_folder or not os.path.exists(self.data_folder):
            print(f"Data folder existiert nicht: {self.data_folder}")
            return None, None, None, None, None

        files = []
        for f in os.listdir(self.data_folder):
            if f.endswith(".csv"):
                files.append(f)
        if not files:
            print(f"Keine CSV-Dateien gefunden in {self.data_folder}")
            return None, None, None, None, None

        #Labels vorbereiten
        known_labels = sorted(list(self.label_map.values()))
        self.label_encoder.fit(known_labels)
        self.one_hot_encoder.fit(self.label_encoder.transform(known_labels).reshape(-1, 1))

        all_Xs, all_ys, all_groups, session_info = [], [], [], []
        session_id = 0

        for filename in files:
            label_str = "Unknown"

            for key, val in self.label_map.items():
                if key in filename:
                    label_str = val
                    break
            if label_str == "Unknown":
                continue

            data = self.load_data(os.path.join(self.data_folder, filename), fixed_length)

            if data is not None:
                all_Xs.append(data)
                all_ys.append(label_str)
                all_groups.append(session_id)
                session_info.append({
                    'session_id': session_id,
                    'filename': filename,
                    'label': label_str
                })
                session_id += 1

        X_all = np.array(all_Xs, dtype=np.float32)
        y_int = self.label_encoder.transform(all_ys)
        y_all = self.one_hot_encoder.transform(y_int.reshape(-1, 1))
        groups = np.array(all_groups)

        return X_all, y_all, groups, session_info, self.label_encoder