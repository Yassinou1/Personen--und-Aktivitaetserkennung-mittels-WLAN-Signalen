import os
import numpy as np
import matplotlib.pyplot as plt
from Preprocessing.ESP_Preprocessing import ESP_Preprocessing
from Validation.ESP_Group_KFold import ESP_Group_KFold
from models.ESP_model import lstm_model

# =====================================================================
# HILFSFUNKTIONEN ZUM PLOTEN
# =====================================================================

def plot_training_history(history, model_name, augmentation_status):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history['accuracy'], label='Train', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    ax1.set_title(f'{model_name} - Accuracy ({augmentation_status})', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.legend(loc='lower right', fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history['loss'], label='Train', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation', linewidth=2)
    ax2.set_title(f'{model_name} - Loss ({augmentation_status})', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.legend(loc='upper right', fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def train_and_evaluate_model(model, X_train, y_train, X_test, y_test,
                             model_name, augmentation_status, epochs=20, batch_size=16):
    print(f"\n{'-' * 80}")
    print(f"Training: {model_name} ({augmentation_status})")
    print(f"{'-' * 80}")

    history = model.train(X_train, y_train, X_test, y_test,
                          epochs=epochs, batch_size=batch_size)

    plot_training_history(history, model_name, augmentation_status)

    print(f"\nEvaluiere {model_name} ({augmentation_status})...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test)

    print(f"\n{model_name} ({augmentation_status}) - Finale Test Accuracy: {test_accuracy:.4f}")
    print(f"{model_name} ({augmentation_status}) - Finale Test Loss: {test_loss:.4f}")

    return history, test_accuracy, test_loss

#Vergleich mehrerer Ergebenisse
def compare_results(results_list, config_names):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    x = np.arange(len(config_names))
    means = [r['mean_accuracy'] * 100 for r in results_list]
    stds = [r['std_accuracy'] * 100 for r in results_list]

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    width = 0.6

    bars1 = ax1.bar(x, means, width, yerr=stds, capsize=8,
                    color=colors[:len(config_names)],
                    edgecolor='black', linewidth=2, alpha=0.85,
                    error_kw={'linewidth': 2, 'ecolor': 'darkgray'})

    for bar, mean, std in zip(bars1, means, stds):
        height = bar.get_height()
        y_pos = height + std + 2
        ax1.text(bar.get_x() + bar.get_width() / 2., y_pos,
                 f'{mean:.2f}%',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax1.text(bar.get_x() + bar.get_width() / 2., height / 2,
                 f'±{std:.2f}%',
                 ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    ax1.set_ylabel('Mean Accuracy (%)', fontsize=14, fontweight='bold')
    ax1.set_title('CSI Group K-Fold: Accuracy Vergleich',
                  fontsize=15, fontweight='bold', pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(config_names, fontsize=11, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_ylim([0, 110])
    ax1.set_axisbelow(True)

    #Loss
    means_loss = [r['mean_loss'] for r in results_list]
    stds_loss = [r['std_loss'] for r in results_list]

    bars2 = ax2.bar(x, means_loss, width, yerr=stds_loss, capsize=8,
                    color=colors[:len(config_names)],
                    edgecolor='black', linewidth=2, alpha=0.85,
                    error_kw={'linewidth': 2, 'ecolor': 'darkgray'})

    for bar, mean, std in zip(bars2, means_loss, stds_loss):
        height = bar.get_height()
        y_pos = height + std + max(means_loss) * 0.05
        ax2.text(bar.get_x() + bar.get_width() / 2., y_pos,
                 f'{mean:.4f}',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax2.text(bar.get_x() + bar.get_width() / 2., height / 2,
                 f'±{std:.4f}',
                 ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    ax2.set_ylabel('Mean Loss', fontsize=14, fontweight='bold')
    ax2.set_title('CSI Group K-Fold: Loss Vergleich',
                  fontsize=15, fontweight='bold', pad=15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(config_names, fontsize=11, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    max_loss = max(means_loss)
    max_std = max(stds_loss)
    ax2.set_ylim([0, max_loss + max_std + max_loss * 0.2])

    plt.tight_layout()
    plt.show()


# =====================================================================
def main():
    #KONFIGURATION
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(script_dir, '..', 'CSV_Daten')

    AUGMENTATION_FACTOR = 4 #
    EPOCHS = 100
    fixed_length = 200
    BATCH_SIZE = 256 #größere Batchsize aufgrund von mehr Rauschen
    TEST_SIZE = 0.3
    STEP_SIZE = 25
    N_SPLITS = 5  #

    label_map =  { #Anpassen ob Gegebene Daten oder eigene Daten hardcodiert
        "Empty": "Empty",
        "Sitting": "Sitting",
        "Standing": "Standing",
        "Walking": "Walking"

    }

    print("=" * 80)
    print("CSI DATA CLASSIFICATION")
    print("=" * 80)
    print(f"\nKonfiguration:")
    print(f"  Epochs pro Lauf:     {EPOCHS}")
    print(f"  Batch Size:          {BATCH_SIZE}")
    print("   fixed_length =", fixed_length)
    print(f"  Test Size (Std):     {TEST_SIZE}")
    print(f"  Augmentation Factor: {AUGMENTATION_FACTOR}")
    print(f"  Step Size:          {STEP_SIZE}")
    print(f"  Split Size:        {N_SPLITS}")

    # =====================================================================
    #STANDARD TRAIN-TEST SPLIT
    # =====================================================================
    print(f"\n{'#' * 80}")
    print("STANDARD TRAIN-TEST SPLIT")
    print(f"{'#' * 80}")

    #1. Daten laden (ohne Augmentation)
    print("\nLade Daten...")
    preprocessor =  ESP_Preprocessing(data_folder,label_map)

    X_train, X_test, y_train, y_test, label_encoder = preprocessor.prepare_data(
        fixed_length,
        step_size=STEP_SIZE,
        test_size=TEST_SIZE,
        use_augmentation=True,
        augmentation_factor=AUGMENTATION_FACTOR,
        use_smote=True,
    )

    input_shape = (fixed_length, X_train.shape[2])
    num_classes = len(label_encoder.classes_)
    std_results = {}

    print(f"{input_shape}")

    #3. LSTM ohne Aug.
    lstm_model_no_aug = lstm_model(input_shape, num_classes)
    _, acc_lstm_no_aug, _ = train_and_evaluate_model(
        lstm_model_no_aug, X_train, y_train, X_test, y_test,
        "CNN+LSTM Model", f"Step size{STEP_SIZE} ", EPOCHS, BATCH_SIZE
    )
    std_results['Hybrid'] = acc_lstm_no_aug


    #Zusammenfassungs-Plot (Standard Split)
    print("\nErstelle Vergleichsplot (Standard Split)...")
    plt.figure(figsize=(10, 6))
    models = list(std_results.keys())
    accuracies = [std_results[m] * 100 for m in models]
    colors = ['#FF6B6B', '#4ECDC4', '#FF6B6B', '#4ECDC4']

    bars = plt.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{acc:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.ylabel('Test Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Vergleich: Standard Train/Test Split', fontsize=14, fontweight='bold', pad=20)
    plt.ylim([0, 100])
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()

    ###
    print(f"\n{'#' * 80}")
    print("GROUPED KFOLD RESULTS")
    print(f"{'#' * 80}")

    model_params = {'input_shape': input_shape, 'num_classes': num_classes}
    training_params = {'epochs': EPOCHS, 'batch_size': BATCH_SIZE}

    all_kfold_results = []
    config_names = []

    validator = ESP_Group_KFold(data_folder=data_folder, n_splits=N_SPLITS, shuffle=True, random_state=42, label_map=label_map)
    results = validator.run(model_class=lstm_model, model_params=model_params,
                                            training_params=training_params, fixed_length=fixed_length,
                                            use_augmentation=True, augmentation_factor=AUGMENTATION_FACTOR,)
    
    if results:
        validator.print_summary(f"CNN+LSTM Model Step size{STEP_SIZE}" )
        validator.plot_results(f"CNN+LSTM Model Step size{STEP_SIZE}")
        all_kfold_results.append(results)
        config_names.append(f"CNN+LSTM Model\n Step size{STEP_SIZE}")

    print(f"\n{'=' * 80}")
    print("VERGLEICH ALLER MODELLE (K-FOLD)")
    print(f"{'=' * 80}")

    for name, result in zip(config_names, all_kfold_results):
        clean_name = name.replace('\n', ' ')
        print(f"\n{clean_name}:")
        print(f"  Mean Accuracy: {result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}")
        print(f"  Mean Loss:     {result['mean_loss']:.4f} ± {result['std_loss']:.4f}")

    #Vergleichsplot K-Fold
    compare_results(all_kfold_results, config_names)

if __name__ == "__main__":
    main()