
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

X = np.array([A.flatten(), C.flatten()])
T = np.array([[1, 0], [0, 1]])


def initialiser(graine=0):
    np.random.seed(graine)
    W = np.random.uniform(0, 0.05, (2, 20))
    return W


def propager(W, x):
    s = np.dot(W, x)
    return np.where(s > THETA, 1, 0)


def apprendre(W, x, cible):
    sortie = propager(W, x)
    erreur = cible - sortie
    W += MU * np.outer(erreur, x)
    return np.abs(erreur).sum()


def suivre(W, h):
    erreur = 0
    for i in range(2):
        erreur += np.abs(T[i] - propager(W, X[i])).sum()

    h["erreur"].append(erreur)
    h["norme"].append(np.linalg.norm(W))


def entrainer_sequentiel(W, max_iter=1000):
    h = {"erreur": [], "norme": []}
    suivre(W, h)

    for i in range(2):
        for j in range(max_iter):
            if np.array_equal(propager(W, X[i]), T[i]):
                break

            apprendre(W, X[i], T[i])
            suivre(W, h)

    return h


def entrainer_alterne(W, max_iter=1000):
    h = {"erreur": [], "norme": []}
    suivre(W, h)

    for i in range(max_iter):
        if h["erreur"][-1] == 0:
            break

        apprendre(W, X[i % 2], T[i % 2])
        suivre(W, h)

    return h


def evaluer_bruit(W, probas, essais=1000, graine=1):
    rng = np.random.default_rng(graine)
    taux = []

    for p in probas:
        bons = 0

        for i in range(2):
            for j in range(essais):
                bruit = rng.random(20) < p
                x = np.where(bruit, 1 - X[i], X[i])

                if np.array_equal(propager(W, x), T[i]):
                    bons += 1

        taux.append(bons / (2 * essais))

    return np.array(taux)


def main():
    fig, axes = plt.subplots(1, 2)

    for ax, motif, nom in zip(axes, [A, C], ["A", "C"]):
        ax.imshow(motif, cmap="gray_r")
        ax.set_title(nom)

    fig.savefig("motifs.png")

    methodes = {
        "Sequentiel": entrainer_sequentiel,
        "Alterne": entrainer_alterne
    }

    probas = np.linspace(0, 1, 21)

    fig_app, axes_app = plt.subplots(2, 1, sharex=True)
    fig_bruit, ax_bruit = plt.subplots()
    fig_w, axes_w = plt.subplots(2, 2)

    for ligne, (nom, entrainer) in enumerate(methodes.items()):
        W = initialiser()
        h = entrainer(W)

        style = "-" if ligne == 0 else "--"

        print(nom, ":", len(h["erreur"]) - 1,
              "présentations, erreur finale :", h["erreur"][-1])

        axes_app[0].step(range(len(h["erreur"])), h["erreur"],
                         where="post", label=nom, linestyle=style)

        axes_app[1].plot(h["norme"], label=nom, linestyle=style)

        ax_bruit.plot(probas, evaluer_bruit(W, probas),
                      marker="o", label=nom, linestyle=style)

        for j, lettre in enumerate(["A", "C"]):
            image = axes_w[ligne, j].imshow(
                W[j].reshape(FORME), cmap="coolwarm"
            )
            axes_w[ligne, j].set_title(nom + ", sortie " + lettre)
            fig_w.colorbar(image, ax=axes_w[ligne, j])

    axes_app[0].set_ylabel("Erreur sur A et C")
    axes_app[1].set_ylabel("Norme des poids")
    axes_app[1].set_xlabel("Présentations")
    axes_app[0].legend()

    ax_bruit.set_xlabel("Probabilité d'inversion")
    ax_bruit.set_ylabel("Taux de reconnaissance")
    ax_bruit.legend()

    fig_w.tight_layout()

    fig_app.savefig("apprentissage.png")
    fig_bruit.savefig("bruit.png")
    fig_w.savefig("poids.png")

    plt.show()


if __name__ == "__main__":
    main()
