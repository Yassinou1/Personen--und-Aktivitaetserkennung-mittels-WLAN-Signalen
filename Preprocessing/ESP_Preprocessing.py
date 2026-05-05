import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from Preprocessing.CSI_Preprocessing import CSI_Preprocessing

class ESP_Preprocessing(CSI_Preprocessing):

    def __init__(self, data_folder=None, label_map=None):
        super().__init__(data_folder=data_folder, label_map=label_map)

    def apply_hampel_and_savgol(self, data):

        df = pd.DataFrame(data)
        rolling_median = df.rolling(window=5, center=True).median()
        rolling_mad = (df - rolling_median).abs().rolling(window=5, center=True).median()

        outliers = np.abs(df - rolling_median) > (3 * 1.4826 * rolling_mad)
        df_clean = df.mask(outliers, rolling_median)
        df_clean = df_clean.bfill().ffill()
        data_hampel = df_clean.values

        try:
            data_filtered = savgol_filter(data_hampel, window_length=11, polyorder=3, axis=0)
        except ValueError:
            data_filtered = data_hampel

        return data_filtered

    def apply_smote(self, X_train, y_train):
        n_samples, n_timesteps, n_features = X_train.shape
        X_reshaped = X_train.reshape(n_samples, n_timesteps * n_features)
        y_integers = np.argmax(y_train, axis=1)

        smote = SMOTE(random_state=42)
        X_res, y_res_int = smote.fit_resample(X_reshaped, y_integers)

        X_res_3d = X_res.reshape(-1, n_timesteps, n_features)
        y_res_cat = self.one_hot_encoder.transform(y_res_int.reshape(-1, 1))

        return X_res_3d, y_res_cat

    def extract_windows(self, file_path, window_size=50, step_size=50):
        try:
            df = pd.read_csv(file_path, dtype=np.float32)
            df.fillna(0, inplace=True)
            data = df.select_dtypes(include=[np.number]).values

            null_indices = [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63] #Entfernen der Nullsubcarriers
            valid_indices = [i for i in range(data.shape[1]) if i not in null_indices]
            data = data[:, valid_indices]

            windows = []
            for start in range(0, len(data) - window_size + 1, step_size):
                window = data[start:start + window_size]
                window_filtered = self.apply_hampel_and_savgol(window)
                windows.append(window_filtered)

            if len(windows) == 0 and len(data) > 0:
                padding = np.zeros((window_size - len(data), data.shape[1]), dtype=np.float32)
                padded_data = np.vstack([data, padding])
                windows.append(self.apply_hampel_and_savgol(padded_data))

            return np.array(windows, dtype=np.float32)

        except Exception as e:
            print(f"Fehler beim Laden von {file_path}: {e}")
            return None

        except Exception as e:
            print(f"Fehler beim Laden von {file_path}: {e}")
            return None

    def prepare_data(self, fixed_length=50, step_size=50, test_size=0.2, use_augmentation=False,
                     augmentation_factor=2, use_smote=False):

        if not self.data_folder or not os.path.exists(self.data_folder):
            print("Kein gültiger data_folder gesetzt!")
            return None, None, None, None, None

        files = [f for f in os.listdir(self.data_folder) if f.endswith(".csv")]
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

            windows = self.extract_windows(os.path.join(self.data_folder, filename), fixed_length, step_size)
            if windows is not None:
                for w in windows:
                    all_Xs.append(w)
                    all_ys.append(label_str)

        X_all = np.array(all_Xs, dtype=np.float32)
        y_int = self.label_encoder.transform(all_ys)
        y_final = self.one_hot_encoder.transform(y_int.reshape(-1, 1))

        print("\n" + "=" * 50)
        print("DATENSATZ STATISTIKEN (Vor dem Split)")
        print("=" * 50)
        print(f"Insgesamt extrahierte Fenster: {len(X_all)}")
        unique_classes, counts = np.unique(all_ys, return_counts=True)
        for cls, count in zip(unique_classes, counts):
            print(f" -> {cls}: {count} Fenster")
        print("=" * 50 + "\n")

        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_final, test_size=test_size, random_state=42, shuffle=True, stratify=y_int
        )

        if use_smote:
            X_train, y_train = self.apply_smote(X_train, y_train)

        if use_augmentation and augmentation_factor > 1:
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

    def prepare_data_for_kfold(self, fixed_length=50, step_size=50):
        if not self.data_folder or not os.path.exists(self.data_folder):
            print("Kein gültiger data_folder gesetzt!")
            return None, None, None, None, None

        files = [f for f in os.listdir(self.data_folder) if f.endswith(".csv")]
        if not files:
            return None, None, None, None, None

        known_labels = sorted(list(self.label_map.values()))
        self.label_encoder.fit(known_labels)
        self.one_hot_encoder.fit(self.label_encoder.transform(known_labels).reshape(-1, 1))

        all_Xs, all_ys, all_groups = [], [], []
        session_info = []
        group_id = 0

        for filename in files:
            label_str = "Unknown"
            for key, val in self.label_map.items():
                if key in filename:
                    label_str = val
                    break
            if label_str == "Unknown":
                continue

            windows = self.extract_windows(os.path.join(self.data_folder, filename), window_size=fixed_length,
                                           step_size=step_size)

            if windows is not None and len(windows) > 0:
                for w in windows:
                    all_Xs.append(w)
                    all_ys.append(label_str)
                    all_groups.append(group_id)

                    session_info.append({
                        'group_id': group_id,
                        'filename': filename,
                        'label': label_str
                    })

                group_id += 1

        X_all = np.array(all_Xs, dtype=np.float32)
        y_int = self.label_encoder.transform(all_ys)
        y_final = self.one_hot_encoder.transform(y_int.reshape(-1, 1))
        groups = np.array(all_groups)

        return X_all, y_final, groups, session_info, self.label_encoder