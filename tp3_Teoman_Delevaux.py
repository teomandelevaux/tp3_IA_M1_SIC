"""TD3 - Perceptron : classification des motifs 'A' et 'C' (grilles 5 lignes x 4 colonnes)"""
import numpy as np
import matplotlib.pyplot as plt

FORME = (5, 4)
THETA = 1.0
MU = 0.1

A = np.array([[0, 1, 1, 0],
              [1, 0, 0, 1],
              [1, 1, 1, 1],
              [1, 0, 0, 1],
              [1, 0, 0, 1]])
C = np.array([[0, 1, 1, 1],
              [1, 0, 0, 0],
              [1, 0, 0, 0],
              [1, 0, 0, 0],
              [0, 1, 1, 1]])

X = np.array([A.ravel(), C.ravel()])   
T = np.array([[1, 0], [0, 1]])         

def initialiser(graine=0):
    """Petits poids aléatoires : matrice 2 sorties x 20 entrées"""
    return np.random.default_rng(graine).uniform(0, 0.05, size=(2, 20))


def propager(W, x):
    """Équation (1). Convention : Heaviside vaut 1 seulement si l'argument est > 0"""
    return np.where(W @ x - THETA > 0, 1, 0)


def apprendre(W, x, cible):
    """Équation (2), W modifiée sur place. Renvoie l'erreur AVANT correction"""
    ecart = cible - propager(W, x)
    W += MU * np.outer(ecart, x)
    return np.abs(ecart).sum()


def suivre(W, historique):
    """Mesure l'état du réseau sur les DEUX motifs"""
    erreur = sum(np.abs(T[i] - propager(W, X[i])).sum() for i in range(2))
    historique["erreur"].append(erreur)
    historique["norme"].append(np.linalg.norm(W))


def entrainer_sequentiel(W, max_iter=1000):
    """Méthode 1 : A jusqu'à réussite, puis C jusqu'à réussite"""
    h = {"erreur": [], "norme": []}
    suivre(W, h)
    for i in range(2):
        for _ in range(max_iter):
            if np.array_equal(propager(W, X[i]), T[i]):
                break
            apprendre(W, X[i], T[i])
            suivre(W, h)
    return h


def entrainer_alterne(W, max_iter=1000):
    """Méthode 2 : A, C, A, C... jusqu'à ce que les deux soient corrects"""
    h = {"erreur": [], "norme": []}
    suivre(W, h)
    for n in range(max_iter):
        if h["erreur"][-1] == 0:
            break
        apprendre(W, X[n % 2], T[n % 2])
        suivre(W, h)
    return h


def evaluer_bruit(W, probas, essais=1000, graine=1):
    """Taux de bonnes réponses quand chaque pixel est inversé avec probabilité p"""
    rng = np.random.default_rng(graine)
    taux = []
    for p in probas:
        bons = 0
        for i in range(2):
            for _ in range(essais):
                inverser = rng.random(20) < p
                x = np.where(inverser, 1 - X[i], X[i])
                bons += np.array_equal(propager(W, x), T[i])
        taux.append(bons / (2 * essais))
    return np.array(taux)


def main():
    fig, axes = plt.subplots(1, 2)
    for ax, motif, nom in zip(axes, (A, C), "AC"):
        ax.imshow(motif, cmap="gray_r")   # gray_r : 1 = noir, 0 = blanc
        ax.set_title(nom)
    fig.savefig("motifs.png")

    methodes = {"Séquentiel": entrainer_sequentiel, "Alterné": entrainer_alterne}
    probas = np.linspace(0, 1, 21)
    fig_app, axes_app = plt.subplots(2, 1, sharex=True)
    fig_bruit, ax_bruit = plt.subplots()
    fig_w, axes_w = plt.subplots(2, 2)

    for ligne, (nom, entrainer) in enumerate(methodes.items()):
        W = initialiser()
        h = entrainer(W)
        style = "-" if nom == "Séquentiel" else "--"
        print(f"{nom} : {len(h['erreur']) - 1} présentations, erreur finale {h['erreur'][-1]}")

        axes_app[0].step(range(len(h["erreur"])), h["erreur"], where="post", label=nom, linestyle=style)
        axes_app[1].plot(h["norme"], label=nom, linestyle=style)
        ax_bruit.plot(probas, evaluer_bruit(W, probas), marker="o", label=nom, linestyle=style)
        for j, lettre in enumerate("AC"):
            image = axes_w[ligne, j].imshow(W[j].reshape(FORME), cmap="coolwarm")
            axes_w[ligne, j].set_title(f"{nom}, sortie {lettre}")
            fig_w.colorbar(image, ax=axes_w[ligne, j])

    axes_app[0].set_ylabel("Erreur sur A et C")
    axes_app[1].set_ylabel("Norme des poids")
    axes_app[1].set_xlabel("Présentations")
    axes_app[0].legend()
    ax_bruit.set_xlabel("p (probabilité d'inversion)")
    ax_bruit.set_ylabel("Taux de reconnaissance")
    ax_bruit.legend()
    fig_w.tight_layout()

    fig_app.savefig("apprentissage.png")
    fig_bruit.savefig("bruit.png")
    fig_w.savefig("poids.png")
    plt.show()


if __name__ == "__main__":
    main()