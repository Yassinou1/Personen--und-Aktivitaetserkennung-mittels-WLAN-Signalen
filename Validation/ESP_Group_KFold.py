import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from Preprocessing.ESP_Preprocessing import ESP_Preprocessing


class ESP_Group_KFold:
    def __init__(self, data_folder, n_splits=5, shuffle=True, random_state=42, label_map = None):
        self.data_folder = data_folder
        if label_map is None:
            raise ValueError("Kein 'label_map' Dictionary übergeben!")
        self.label_map = label_map
        self.preprocessor = ESP_Preprocessing(data_folder=self.data_folder,label_map=label_map)
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.results = None
        np.random.seed(random_state)

    def run(self, model_class, model_params, training_params,
            fixed_length=500, use_augmentation=False, augmentation_factor=2):

        result = self.preprocessor.prepare_data_for_kfold(fixed_length=fixed_length)
        if result[0] is None:  #Fehler beim Laden
            return None

        X_all, y_all, groups, session_info, _ = result

        gkf = GroupKFold(n_splits=self.n_splits)
        fold_accuracies, fold_losses, fold_histories = [], [], []
        trained_models, fold_details = [], []

        #Opt. Shuffle damit Folds variieren
        group_indices = np.arange(len(X_all))
        if self.shuffle:
            np.random.shuffle(group_indices)
            X_all = X_all[group_indices]
            y_all = y_all[group_indices]
            groups = groups[group_indices]
            session_info = [session_info[i] for i in group_indices]

        print(f"\nSessions pro Label:")
        label_counts = {}
        for info in session_info:
            label = info['label']
            label_counts[label] = label_counts.get(label, 0) + 1
        for label, count in sorted(label_counts.items()):
            print(f"  {label}: {count} sessions")

        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_all, y_all, groups), 1):
            print(f"\n--- Fold {fold_idx}/{self.n_splits} ---")

            X_train_fold, X_val_fold = X_all[train_idx], X_all[val_idx]
            y_train_fold, y_val_fold = y_all[train_idx], y_all[val_idx]

            train_sessions = [session_info[i]['filename'] for i in train_idx]
            val_sessions = [session_info[i]['filename'] for i in val_idx]

            print(f"Train Sessions ({len(train_sessions)}): {', '.join(train_sessions[:3])}...")
            print(f"Val Sessions ({len(val_sessions)}): {', '.join(val_sessions)}")

            #Augmentation auf Train-Fold
            if use_augmentation:
                augmented_X, augmented_y = [], []
                for i in range(len(X_train_fold)):
                    augmented_X.append(X_train_fold[i])
                    augmented_y.append(y_train_fold[i])
                    for _ in range(augmentation_factor - 1):
                        augmented_X.append(self.preprocessor._augment_data(X_train_fold[i]))
                        augmented_y.append(y_train_fold[i])

                X_train_fold = np.array(augmented_X, dtype=np.float32)
                y_train_fold = np.array(augmented_y, dtype=np.float32)

            #Scaling
            X_train_fold, X_val_fold = self.preprocessor.scale_3d_data(X_train_fold, X_val_fold)

            model = model_class(**model_params)
            history = model.train(
                X_train_fold, y_train_fold,
                X_val_fold, y_val_fold,
                **training_params
            )

            val_loss, val_acc = model.evaluate(X_val_fold, y_val_fold)
            print(f"Fold {fold_idx} Ergebnis: Accuracy = {val_acc:.4f}, Loss = {val_loss:.4f}")

            fold_accuracies.append(val_acc)
            fold_losses.append(val_loss)
            fold_histories.append(history)
            trained_models.append(model)
            fold_details.append({
                'fold': fold_idx,
                'train_sessions': train_sessions,
                'val_sessions': val_sessions,
                'accuracy': val_acc,
                'loss': val_loss
            })

        self.results = {
            'fold_accuracies': fold_accuracies,
            'fold_losses': fold_losses,
            'fold_histories': fold_histories,
            'models': trained_models,
            'fold_details': fold_details,
            'mean_accuracy': np.mean(fold_accuracies),
            'std_accuracy': np.std(fold_accuracies),
            'mean_loss': np.mean(fold_losses),
            'std_loss': np.std(fold_losses),
            'min_accuracy': min(fold_accuracies),
            'max_accuracy': max(fold_accuracies),
            'n_folds': self.n_splits
        }

        return self.results

    def print_summary(self, model_name="Model"):
        if self.results is None:
            print("Keine Ergebnisse!")
            return

        print(f"\n{'=' * 80}")
        print(f"CSI GROUP K-FOLD ZUSAMMENFASSUNG - {model_name}")
        print(f"{'=' * 80}")

        print(f"\nPro Fold:")
        for detail in self.results['fold_details']:
            print(f"  Fold {detail['fold']}: Acc = {detail['accuracy']:.4f}, "
                  f"Loss = {detail['loss']:.4f}")
            print(f"    Val Sessions: {', '.join(detail['val_sessions'])}")

        print(f"\nGesamtstatistik:")
        print(f"  Mean Accuracy: {self.results['mean_accuracy']:.4f} ± {self.results['std_accuracy']:.4f}")
        print(f"  Mean Loss:     {self.results['mean_loss']:.4f} ± {self.results['std_loss']:.4f}")
        print(f"  Min Accuracy:  {self.results['min_accuracy']:.4f}")
        print(f"  Max Accuracy:  {self.results['max_accuracy']:.4f}")
        print(f"  Range:         {self.results['max_accuracy'] - self.results['min_accuracy']:.4f}")

    def plot_results(self, model_name="Model"):
        if self.results is None:
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        #1. Accuracy pro Fold
        ax1 = axes[0, 0]
        folds = [f"Fold {i + 1}" for i in range(self.n_splits)]
        accuracies = [acc * 100 for acc in self.results['fold_accuracies']]

        bars = ax1.bar(folds, accuracies, color='skyblue', edgecolor='black', linewidth=1.5)
        ax1.axhline(y=self.results['mean_accuracy'] * 100, color='red', linestyle='--',
                    linewidth=2, label=f'Mean: {self.results["mean_accuracy"] * 100:.2f}%')

        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 1,
                     f'{acc:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

        ax1.set_ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title(f'{model_name} - Validatoin Accuracy pro Fold (Group K-Fold)',
                      fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim([0, 110])

        #2. Box Plot
        ax2 = axes[0, 1]
        ax2.boxplot([acc * 100 for acc in self.results['fold_accuracies']],
                    labels=['Accuracy'], widths=0.5)
        ax2.set_ylabel('Validation Accuracy (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Validation Accuracy Verteilung', fontsize=13, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)

        #3. Training Curves
        ax3 = axes[1, 0]
        for i, history in enumerate(self.results['fold_histories'], 1):
            if hasattr(history, 'history'):
                ax3.plot(history.history['val_accuracy'], label=f'Fold {i}', alpha=0.7)

        ax3.set_xlabel('Epoch', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Validation Accuracy', fontsize=12, fontweight='bold')
        ax3.set_title('Val Accuracy über Epochs', fontsize=13, fontweight='bold')
        ax3.legend(loc='lower right', fontsize=9)
        ax3.grid(alpha=0.3)

        #4. Loss pro Fold
        ax4 = axes[1, 1]
        losses = self.results['fold_losses']
        bars = ax4.bar(folds, losses, color='salmon', edgecolor='black', linewidth=1.5)
        ax4.axhline(y=self.results['mean_loss'], color='red', linestyle='--',
                    linewidth=2, label=f'Mean: {self.results["mean_loss"]:.4f}')

        for bar, loss in zip(bars, losses):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{loss:.4f}', ha='center', va='bottom', fontsize=9)

        ax4.set_ylabel('Validation Loss', fontsize=12, fontweight='bold')
        ax4.set_title(f'{model_name} - Validation Loss pro Fold', fontsize=13, fontweight='bold')
        ax4.legend()
        ax4.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.show()