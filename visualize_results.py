import json
import os
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_json(filename):
    path = os.path.join(BASE_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_part1(results):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Partie I - Résultats MLP", fontsize=16)

    # Accuracy / precision / recall / f1
    metrics = ["accuracy", "precision", "recall", "f1"]
    scores = [results.get(m, None) for m in metrics]
    axes[0, 0].bar(metrics, scores, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    axes[0, 0].set_title("Metrics de classification")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_ylabel("Score")

    # Confusion matrix
    cm = np.array(results.get("confusion_matrix", [[0, 0], [0, 0]]))
    im = axes[0, 1].imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0, 1].text(j, i, cm[i, j], ha="center", va="center", color="black")
    axes[0, 1].set_title("Matrice de confusion")
    axes[0, 1].set_xlabel("Prédiction")
    axes[0, 1].set_ylabel("Vérité")
    fig.colorbar(im, ax=axes[0, 1])

    # Comparaison des initialisations
    init = results.get("init_comparison", {})
    for name, data in init.items():
        axes[1, 0].plot(data.get("final_losses", []), label=name)
    axes[1, 0].set_title("Perte finale par initialisation")
    axes[1, 0].set_xlabel("Dernières itérations")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()

    val_accs = [init[name]["best_val_acc"] for name in init]
    axes[1, 1].bar(list(init.keys()), val_accs, color=["#4c72b0", "#55a868", "#c44e52"])
    axes[1, 1].set_title("Meilleure accuracy de validation")
    axes[1, 1].set_ylim(0, 1)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def plot_part2(results):
    labels = list(results.keys())
    val_acc = [results[k]["val_acc"] for k in labels]
    test_acc = [results[k]["test_acc"] for k in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, val_acc, width, label="Validation")
    ax.bar(x + width / 2, test_acc, width, label="Test")
    ax.set_title("Partie II - Précision des architectures CNN / MLP image")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_part3(results):
    lm = results.get("lm_comparison", {})
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    fig.suptitle("Partie III - RNN / LSTM / GRU et Seq2Seq", fontsize=16)

    for name, data in lm.items():
        axes[0].plot(data.get("perplexity_curve", []), label=f"{name.upper()}")
    axes[0].set_title("Courbe de perplexité de validation")
    axes[0].set_xlabel("Épochs")
    axes[0].set_ylabel("Perplexité")
    axes[0].legend()

    axes[1].bar(["Greedy", "Beam"], [results.get("greedy_acc", 0), results.get("beam_acc", 0)], color=["#4c72b0", "#55a868"])
    axes[1].set_title("Accuracy Seq2Seq")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Accuracy")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def main():
    part1_file = os.path.join(BASE_DIR, "part1_results.json")
    part2_file = os.path.join(BASE_DIR, "part2_results.json")
    part3_file = os.path.join(BASE_DIR, "part3_results.json")

    if os.path.exists(part1_file):
        print("Affichage des résultats de la Partie I...")
        plot_part1(load_json("part1_results.json"))
    else:
        print("Fichier part1_results.json manquant.")

    if os.path.exists(part2_file):
        print("Affichage des résultats de la Partie II...")
        plot_part2(load_json("part2_results.json"))
    else:
        print("Fichier part2_results.json manquant.")

    if os.path.exists(part3_file):
        print("Affichage des résultats de la Partie III...")
        plot_part3(load_json("part3_results.json"))
    else:
        print("Fichier part3_results.json manquant.")


if __name__ == "__main__":
    main()
