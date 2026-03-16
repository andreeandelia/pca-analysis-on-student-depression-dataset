import pandas as pd
from pandas import DataFrame
from pandas.api.types import is_numeric_dtype
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sb


def nan_replace(df):
    for col in df.columns:
        if df[col].isna().any():
            if is_numeric_dtype(df[col]):
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                modul = df[col].mode()
                if len(modul) > 0:
                    df[col].fillna(modul[0], inplace=True)


def to_dataframe(x, nume_randuri=None, nume_coloane=None, nume_fisier=None):
    df = pd.DataFrame(data=x, index=nume_randuri, columns=nume_coloane)
    if nume_fisier is not None:
        df.to_csv(nume_fisier)
    return df


# metode grafice
def corelograma(t, vmin=-1, vmax=1, titlu="Corelatii factoriale", figsize=(10, 8)):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(1, 1, 1)

    ax.set_title(titlu, fontdict={"fontsize": 14, "color": "b"})

    ax_ = sb.heatmap(t, vmin=vmin, vmax=vmax, cmap="RdYlBu", annot=False, ax=ax)
    ax_.set_xticklabels(t.columns, rotation=30, ha="right")
    plt.tight_layout()
    plt.show()


def scree_plot(alpha, titlu="Valori proprii"):
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)

    ax.set_title(titlu, fontdict={"fontsize": 14, "color": "b"})
    ax.set_xlabel("Componenta")
    ax.set_ylabel("Valoare proprie")
    ax.plot(range(1, len(alpha) + 1), alpha, marker="o")
    ax.axhline(1, linestyle="--")
    plt.tight_layout()
    plt.show()


def cumulative_variance_plot(alpha, titlu="Varianta explicata cumulativ"):
    pondere = np.cumsum(alpha / np.sum(alpha))
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)

    ax.set_title(titlu, fontdict={"fontsize": 14, "color": "b"})
    ax.set_xlabel("Numar componente")
    ax.set_ylabel("Proportie cumulativa")
    ax.plot(range(1, len(pondere) + 1), pondere, marker="o")
    ax.axhline(0.80, linestyle="--")
    plt.tight_layout()
    plt.show()


def plot_corelatii(t, var_x, var_y, titlu="Plot corelatii", aspect=1):
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(1, 1, 1)

    ax.set_title(titlu, fontdict={"fontsize": 14, "color": "b"})
    ax.set_xlabel(var_x, fontdict={"fontsize": 12, "color": "b"})
    ax.set_ylabel(var_y, fontdict={"fontsize": 12, "color": "b"})

    ax.set_aspect(aspect)

    theta = np.arange(0, 2 * np.pi, 0.01)
    ax.plot(np.cos(theta), np.sin(theta), color="b")

    ax.axhline(0)
    ax.axvline(0)

    ax.scatter(t[var_x], t[var_y], s=50)

    for i in range(len(t)):
        ax.text(t[var_x].iloc[i], t[var_y].iloc[i], t.index[i])

    plt.tight_layout()
    plt.show()


def plot_scores(t, var_x, var_y, hue=None, titlu="Plot componente", sample=4000):
    if sample is not None and len(t) > sample:
        t = t.sample(sample, random_state=42)

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.set_title(titlu, fontdict={"fontsize": 14, "color": "b"})
    ax.set_xlabel(var_x, fontdict={"fontsize": 12, "color": "b"})
    ax.set_ylabel(var_y, fontdict={"fontsize": 12, "color": "b"})

    if hue is None:
        ax.scatter(t[var_x], t[var_y], alpha=0.25, s=10)
    else:
        for g in sorted(t[hue].dropna().unique()):
            sub = t[t[hue] == g]
            ax.scatter(sub[var_x], sub[var_y], alpha=0.25, s=10, label=f"{hue}={g}")
        ax.legend(frameon=False)

    ax.axhline(0)
    ax.axvline(0)
    plt.tight_layout()
    plt.show()
