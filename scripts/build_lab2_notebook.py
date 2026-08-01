from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell


NOTEBOOK_PATH = Path("lab_2/MAP_2025_LAB2_HR.ipynb")
GENERATED_FLAG = "lab2_generated"


def md_cell(text: str):
    cell = new_markdown_cell(text.strip())
    cell.metadata[GENERATED_FLAG] = True
    return cell


def code_cell(text: str):
    cell = new_code_cell(text.strip("\n"))
    cell.metadata[GENERATED_FLAG] = True
    return cell


SETUP_CODE = """
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="No frequency information was provided.*")
warnings.filterwarnings("ignore", message="Non-stationary starting autoregressive parameters found.*")
warnings.filterwarnings("ignore", message="Non-invertible starting MA parameters found.*")

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(style="whitegrid", context="notebook")


def add_point_labels(ax, x, y, labels, dx=0.02, dy=0.02):
    for xi, yi, label in zip(x, y, labels):
        ax.text(xi + dx, yi + dy, str(label), fontsize=9)


def classical_scaling(distance_matrix, n_components=2):
    squared = np.square(distance_matrix)
    n = squared.shape[0]
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ squared @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    kept = np.clip(eigenvalues[:n_components], 0, None)
    coordinates = eigenvectors[:, :n_components] @ np.diag(np.sqrt(kept))
    reconstructed = pairwise_distances(coordinates)
    stress = np.sqrt(np.sum((distance_matrix - reconstructed) ** 2) / np.sum(distance_matrix ** 2))
    return coordinates, eigenvalues, stress


def correspondence_analysis(table):
    observed = table.to_numpy(dtype=float)
    proportions = observed / observed.sum()
    row_masses = proportions.sum(axis=1)
    col_masses = proportions.sum(axis=0)
    row_scale = np.diag(1 / np.sqrt(row_masses))
    col_scale = np.diag(1 / np.sqrt(col_masses))
    standardized = row_scale @ (proportions - np.outer(row_masses, col_masses)) @ col_scale
    u, singular_values, vt = np.linalg.svd(standardized, full_matrices=False)
    eigenvalues = singular_values**2
    row_coords = row_scale @ u @ np.diag(singular_values)
    col_coords = col_scale @ vt.T @ np.diag(singular_values)
    explained = eigenvalues / eigenvalues.sum()
    return {
        "row_coords": pd.DataFrame(
            row_coords,
            index=table.index,
            columns=[f"Dim{i}" for i in range(1, row_coords.shape[1] + 1)],
        ),
        "col_coords": pd.DataFrame(
            col_coords,
            index=table.columns,
            columns=[f"Dim{i}" for i in range(1, col_coords.shape[1] + 1)],
        ),
        "eigenvalues": pd.Series(eigenvalues, index=[f"Dim{i}" for i in range(1, len(eigenvalues) + 1)]),
        "explained": pd.Series(explained, index=[f"Dim{i}" for i in range(1, len(explained) + 1)]),
        "total_inertia": float(eigenvalues.sum()),
    }


data_dir = Path("lab_2") if Path("lab_2").exists() else Path(".")
classical = pd.read_csv(data_dir / "classical_data.csv")
classical = classical.rename(columns={"Unnamed: 0": "row_id"}).drop(columns=["row_id"], errors="ignore")
for column in ["category", "composer", "epoch", "country"]:
    classical[column] = classical[column].astype("category")

display(classical.head())
display(
    pd.DataFrame(
        {
            "broj_redaka": [len(classical)],
            "broj_stupaca": [classical.shape[1]],
            "nedostajuce_vrijednosti": [int(classical.isna().sum().sum())],
        }
    )
)
display(classical[["category", "composer", "epoch", "country"]].nunique().rename("broj_razina").to_frame())
"""


TASK_1A_CODE = """
composer_category = pd.crosstab(classical["composer"], classical["category"])
row_means = composer_category.mean(axis=1)
row_stds = composer_category.std(axis=1, ddof=0).replace(0, np.nan)
composer_category_z = composer_category.sub(row_means, axis=0).div(row_stds, axis=0)

verification = pd.DataFrame(
    {
        "min": [
            composer_category_z.mean(axis=1).min(),
            composer_category_z.std(axis=1, ddof=0).min(),
        ],
        "max": [
            composer_category_z.mean(axis=1).max(),
            composer_category_z.std(axis=1, ddof=0).max(),
        ],
    },
    index=["sredina_retka", "sd_retka"],
)

display(composer_category_z.head(10))
display(verification.round(10))
"""


TASK_1B_CODE = """
composer_epoch = classical.groupby("composer", observed=False)["epoch"].agg(lambda s: s.mode().iat[0])
X_all = composer_category_z.loc[composer_epoch.index]
y_all = composer_epoch.astype(str)

lda_all = LinearDiscriminantAnalysis()
lda_all_scores = lda_all.fit_transform(X_all, y_all)
lda_all_df = pd.DataFrame(lda_all_scores[:, :2], columns=["LD1", "LD2"], index=X_all.index)
lda_all_df["epoch"] = y_all.to_numpy()

explained_all = pd.Series(
    lda_all.explained_variance_ratio_,
    index=[f"LD{i}" for i in range(1, len(lda_all.explained_variance_ratio_) + 1)],
    name="udio_objasnjene_varijance",
)

centroids_all = lda_all_df.groupby("epoch", observed=False)[["LD1", "LD2"]].mean()

fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(data=lda_all_df, x="LD1", y="LD2", hue="epoch", s=55, ax=ax)
for epoch_name, row in centroids_all.iterrows():
    ax.text(row["LD1"], row["LD2"], epoch_name, fontsize=9, weight="bold")
ax.set_title("LDA za sva stilska razdoblja")
ax.legend(title="Razdoblje", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()

display(explained_all.to_frame())
"""


TASK_1C_CODE = """
selected_epochs = ["Baroque", "Classical", "Early Romantic", "Romantic", "Late Romantic"]
mask = y_all.isin(selected_epochs)
X_reduced = X_all.loc[mask]
y_reduced = y_all.loc[mask]

lda_reduced = LinearDiscriminantAnalysis()
lda_reduced_scores = lda_reduced.fit_transform(X_reduced, y_reduced)
lda_reduced_df = pd.DataFrame(lda_reduced_scores[:, :2], columns=["LD1", "LD2"], index=X_reduced.index)
lda_reduced_df["epoch"] = y_reduced.to_numpy()

explained_reduced = pd.Series(
    lda_reduced.explained_variance_ratio_,
    index=[f"LD{i}" for i in range(1, len(lda_reduced.explained_variance_ratio_) + 1)],
    name="udio_objasnjene_varijance",
)

centroids_reduced = lda_reduced_df.groupby("epoch", observed=False)[["LD1", "LD2"]].mean()

fig, ax = plt.subplots(figsize=(10, 7))
sns.scatterplot(data=lda_reduced_df, x="LD1", y="LD2", hue="epoch", s=60, ax=ax)
for epoch_name, row in centroids_reduced.iterrows():
    ax.text(row["LD1"], row["LD2"], epoch_name, fontsize=9, weight="bold")
ax.set_title("LDA za reducirani skup razdoblja")
ax.legend(title="Razdoblje", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()

display(explained_reduced.to_frame())
"""


TASK_2A_CODE = """
category_epoch = pd.crosstab(classical["category"], classical["epoch"])
display(category_epoch)
"""


TASK_2B_CODE = """
epoch_profiles = category_epoch.div(category_epoch.sum(axis=0), axis=1)
tv_distance = 0.5 * pairwise_distances(epoch_profiles.T, metric="manhattan")
tv_distance = pd.DataFrame(tv_distance, index=epoch_profiles.columns, columns=epoch_profiles.columns)

tv_pairs = (
    tv_distance.where(np.triu(np.ones(tv_distance.shape), k=1).astype(bool))
    .stack()
    .rename("udaljenost")
    .sort_values()
)

closest_tv_pairs = tv_pairs.head(5).to_frame()
farthest_tv_pairs = tv_pairs.sort_values(ascending=False).head(5).to_frame()

display(tv_distance.round(3))
display(closest_tv_pairs)
display(farthest_tv_pairs)
"""


TASK_2C_CODE = """
mds_metric_coords, mds_metric_eigvals, mds_metric_stress = classical_scaling(tv_distance.to_numpy())
mds_metric_df = pd.DataFrame(
    mds_metric_coords,
    index=tv_distance.index,
    columns=["Dim1", "Dim2"],
)

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(mds_metric_df["Dim1"], mds_metric_df["Dim2"], s=80)
add_point_labels(ax, mds_metric_df["Dim1"], mds_metric_df["Dim2"], mds_metric_df.index, dx=0.02, dy=0.02)
ax.set_title(f"Klasični metrički MDS (stress = {mds_metric_stress:.3f})")
ax.axhline(0, color="gray", linewidth=0.8)
ax.axvline(0, color="gray", linewidth=0.8)
plt.tight_layout()

display(pd.Series(mds_metric_eigvals[:5], index=[f"lambda_{i}" for i in range(1, 6)]).to_frame("prvih_5_svojstvenih"))
"""


TASK_2D_CODE = """
similarity = pd.DataFrame(
    [
        [
            np.sum(
                np.divide(
                    np.minimum(category_epoch.iloc[:, i], category_epoch.iloc[:, j]),
                    np.maximum(category_epoch.iloc[:, i], category_epoch.iloc[:, j]),
                    out=np.ones(len(category_epoch), dtype=float),
                    where=np.maximum(category_epoch.iloc[:, i], category_epoch.iloc[:, j]) != 0,
                )
            )
            for j in range(category_epoch.shape[1])
        ]
        for i in range(category_epoch.shape[1])
    ],
    index=category_epoch.columns,
    columns=category_epoch.columns,
)

similarity_scale = similarity.values.diagonal().max()
dissimilarity = 1 - similarity / similarity_scale

pairs_alt = (
    dissimilarity.where(np.triu(np.ones(dissimilarity.shape), k=1).astype(bool))
    .stack()
    .rename("razlicitost")
    .sort_values()
)

display(similarity.round(3))
display(dissimilarity.round(3))
display(pairs_alt.head(5).to_frame(name="najslicniji_parovi"))
"""


TASK_2E_CODE = """
nonmetric_mds = MDS(
    n_components=2,
    metric=False,
    dissimilarity="precomputed",
    random_state=42,
    n_init=8,
    max_iter=3000,
    normalized_stress="auto",
)
mds_nonmetric_coords = nonmetric_mds.fit_transform(dissimilarity.to_numpy())
mds_nonmetric_df = pd.DataFrame(
    mds_nonmetric_coords,
    index=dissimilarity.index,
    columns=["Dim1", "Dim2"],
)

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(mds_nonmetric_df["Dim1"], mds_nonmetric_df["Dim2"], s=80)
add_point_labels(ax, mds_nonmetric_df["Dim1"], mds_nonmetric_df["Dim2"], mds_nonmetric_df.index, dx=0.02, dy=0.02)
ax.set_title(f"Nemetrički MDS (stress = {nonmetric_mds.stress_:.3f})")
ax.axhline(0, color="gray", linewidth=0.8)
ax.axvline(0, color="gray", linewidth=0.8)
plt.tight_layout()

display(pd.DataFrame({"stress": [nonmetric_mds.stress_]}))
"""


TASK_3A_CODE = """
top_composers = (
    classical.groupby("composer", observed=False)["stars"]
    .sum()
    .sort_values(ascending=False)
    .head(8)
    .index
)

composer_subset = classical[classical["composer"].isin(top_composers)].copy()
top_categories = composer_subset["category"].value_counts().head(8).index
ca_subset = composer_subset[composer_subset["category"].isin(top_categories)].copy()

display(pd.DataFrame({"odabrani_skladatelji": list(top_composers)}))
display(pd.DataFrame({"odabrane_kategorije": list(top_categories)}))
"""


TASK_3B_CODE = """
composer_category_subset = pd.crosstab(ca_subset["composer"], ca_subset["category"])
display(composer_category_subset)
"""


TASK_3C_CODE = """
ca_composer = correspondence_analysis(composer_category_subset)
row_coords = ca_composer["row_coords"]
col_coords = ca_composer["col_coords"]

fig, ax = plt.subplots(figsize=(11, 8))
ax.scatter(row_coords["Dim1"], row_coords["Dim2"], color="#1f77b4", marker="o", s=80, label="Skladatelji")
ax.scatter(col_coords["Dim1"], col_coords["Dim2"], color="#d62728", marker="^", s=90, label="Kategorije")
add_point_labels(ax, row_coords["Dim1"], row_coords["Dim2"], row_coords.index, dx=0.02, dy=0.02)
add_point_labels(ax, col_coords["Dim1"], col_coords["Dim2"], col_coords.index, dx=0.02, dy=0.02)
ax.axhline(0, color="gray", linewidth=0.8)
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_title("Analiza korespondencije: skladatelji i kategorije")
ax.legend()
plt.tight_layout()

display(ca_composer["explained"].to_frame("udio_objasnjene_varijance"))
display(pd.DataFrame({"ukupna_inercija": [ca_composer["total_inertia"]]}))
"""


TASK_3D_CODE = """
selected_countries = ["Germany", "Austria", "Italy", "France", "Hungary", "Russia", "United States"]
country_epoch_subset = classical[classical["country"].isin(selected_countries)].copy()
country_epoch_table = pd.crosstab(country_epoch_subset["country"], country_epoch_subset["epoch"])
ca_country = correspondence_analysis(country_epoch_table)
row_coords_country = ca_country["row_coords"]
col_coords_country = ca_country["col_coords"]

fig, ax = plt.subplots(figsize=(11, 8))
ax.scatter(row_coords_country["Dim1"], row_coords_country["Dim2"], color="#2ca02c", marker="o", s=80, label="Države")
ax.scatter(col_coords_country["Dim1"], col_coords_country["Dim2"], color="#9467bd", marker="s", s=90, label="Razdoblja")
add_point_labels(ax, row_coords_country["Dim1"], row_coords_country["Dim2"], row_coords_country.index, dx=0.02, dy=0.02)
add_point_labels(ax, col_coords_country["Dim1"], col_coords_country["Dim2"], col_coords_country.index, dx=0.02, dy=0.02)
ax.axhline(0, color="gray", linewidth=0.8)
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_title("Analiza korespondencije: države i stilska razdoblja")
ax.legend()
plt.tight_layout()

display(ca_country["explained"].to_frame("udio_objasnjene_varijance"))
display(pd.DataFrame({"ukupna_inercija": [ca_country["total_inertia"]]}))
"""


TASK_4A_CODE = """
prices = pd.read_csv(data_dir / "ETFprices.csv", parse_dates=["Date"]).set_index("Date")
chosen_etf = "SPY"
chosen_prices = prices[chosen_etf].dropna().asfreq("W-MON")
chosen_log_returns = np.log(chosen_prices).diff().dropna()

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(chosen_log_returns.index, chosen_log_returns.values, color="#1f77b4")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_title(f"Tjedni log-prinosi za {chosen_etf}")
ax.set_ylabel("log-prinos")
plt.tight_layout()

display(chosen_log_returns.to_frame(name="log_prinos").head())
"""


TASK_4B_CODE = """
fig, axes = plt.subplots(2, 1, figsize=(11, 8))
plot_acf(chosen_prices, lags=30, ax=axes[0], title=f"ACF cijene za {chosen_etf}")
plot_acf(chosen_log_returns, lags=30, ax=axes[1], title=f"ACF log-prinosa za {chosen_etf}")
plt.tight_layout()
"""


TASK_4C_CODE = """
arma_fits = {}
arma_rows = []

for p in range(4):
    for q in range(4):
        model = ARIMA(chosen_log_returns, order=(p, 0, q), trend="n")
        fit = model.fit()
        arma_fits[(p, q)] = fit
        lb = acorr_ljungbox(fit.resid, lags=[10, 20], return_df=True)
        arma_rows.append(
            {
                "p": p,
                "q": q,
                "aic": fit.aic,
                "bic": fit.bic,
                "lb_pvalue_10": lb["lb_pvalue"].iloc[0],
                "lb_pvalue_20": lb["lb_pvalue"].iloc[1],
                "slozenost": p + q,
            }
        )

arma_table = pd.DataFrame(arma_rows).sort_values(["slozenost", "aic"]).reset_index(drop=True)
acceptable_models = arma_table[
    (arma_table["lb_pvalue_10"] > 0.05) & (arma_table["lb_pvalue_20"] > 0.05)
].copy()

best_model_row = acceptable_models.sort_values(["slozenost", "aic"]).iloc[0]
best_order = (int(best_model_row["p"]), int(best_model_row["q"]))
best_fit = arma_fits[best_order]

display(arma_table.round(4))
display(pd.DataFrame({"odabrani_model": [f"ARMA{best_order}"]}))
display(best_fit.params.rename("procjena").to_frame())

fig, ax = plt.subplots(figsize=(11, 4))
plot_acf(best_fit.resid, lags=30, ax=ax, title=f"ACF reziduala za ARMA{best_order}")
plt.tight_layout()
"""


ADDITIONS = {
    3: [
        md_cell(
            """
Podaci su dosta uredni pa mogu odmah prijeći na tablice i modele. Kategorijske stupce sam prebacio u `category` jer se ostatak vježbe uglavnom svodi na brojanja, grupiranja i usporedbe profila.
"""
        )
    ],
    5: [
        md_cell(
            """
Standardizacija je napravila ono što treba: svaki redak ima sredinu 0 i devijaciju 1. Time uspoređujem raspodjelu kategorija po skladateljima, a ne samo njihov ukupni broj skladbi.
"""
        )
    ],
    7: [
        md_cell(
            """
Na prve dvije diskriminante najjasnije se odvajaju Baroque i Medieval-Renaissance, dok su kasnija razdoblja dosta zbijenija. To mi ima smisla jer su profili kategorija u 19. i 20. stoljeću sličniji nego kad ih usporedim s ranijim razdobljima.
"""
        )
    ],
    9: [
        md_cell(
            """
Na reduciranom skupu prikaz je čišći jer model više ne mora odvajati i najranija i najnovija rubna razdoblja. Baroque i dalje odskače, a prijelaz od Classical prema kasnijim romantičarskim razdobljima vidi se postupnije.
"""
        )
    ],
    11: [
        md_cell(
            """
Ovu tablicu dalje koristim kao profil razdoblja po vrstama skladbi. Tako svako razdoblje opisujem preko raspodjele kategorija, a ne preko pojedinačnih autora.
"""
        )
    ],
    13: [
        md_cell(
            """
Po totalnoj varijacijskoj udaljenosti najbliži su parovi oni koji imaju sličnu raspodjelu kategorija, a to se ovdje dobro poklapa s povijesno bliskim razdobljima. Posebno se ističu Romantic i Late Romantic, te 20th Century i Post-War, dok je Medieval-Renaissance očekivano najudaljeniji od većine novijih razdoblja.
"""
        )
    ],
    15: [
        md_cell(
            """
Na metričkom MDS-u ne dobijem savršenu povijesnu liniju, ali se vidi da se srodna razdoblja često nađu blizu. Stress nije jako malen pa ovaj prikaz više gledam kao sažetak glavnih odnosa nego kao potpuno vjernu geometriju.
"""
        )
    ],
    17: [
        md_cell(
            """
Sličnost sam pretvorio u različitost tako da sam je normalizirao brojem kategorija i oduzeo od 1. Time dijagonala ostaje 0, a parovi s većim preklapanjem dobiju manju različitost. Poredak najbližih parova ostaje sličan kao u 2. b), ali ova mjera malo više naglašava izravno preklapanje kategorija nego razliku u cijelom profilu.
"""
        )
    ],
    19: [
        md_cell(
            """
Nemetrički MDS bolje čuva poredak bliskosti nego same udaljenosti pa ovdje dobijem uredniji raspored i manji stress. Romantic i Late Romantic opet ostaju vrlo blizu, 20th Century i Post-War tvore drugi bliski par, a Medieval-Renaissance i Baroque ostaju izdvojeniji od kasnijih razdoblja.
"""
        )
    ],
    21: [
        md_cell(
            """
Izdvojio sam autore s najvećim ukupnim brojem glasova jer su u ovom skupu i najzastupljeniji. Kategorije sam zatim suzio na najčešće unutar tog podskupa da kontingencijska tablica ne bude rijetka i puna slučajnog šuma.
"""
        )
    ],
    23: [
        md_cell(
            """
Dobivena tablica je dovoljno gusta da se odnosi među skladateljima i kategorijama vide bez puno praznih polja. To je za analizu korespondencije puno zahvalnije nego rad na cijelom skupu odjednom.
"""
        )
    ],
    25: [
        md_cell(
            """
Prve dvije osi nose najveći dio inercije pa se graf može smisleno čitati. Bach i Vivaldi najviše odskaču prema zborsko-orkestralnim i koncertantnim kategorijama, Chopin je najizraženije vezan uz klavirske forme, a Beethoven, Mozart i Brahms su bliže simfoniji, kvartetu i koncertu. Mozart, Brahms i Dvořák su relativno bliže ishodištu pa ih mogu tumačiti kao skladatelje s uravnoteženijim rasporedom kategorija.
"""
        )
    ],
    27: [
        md_cell(
            """
Na grafu se dosta jasno vidi Classical uz Austriju, dok su 20th Century i Post-War povučeni prema Sjedinjenim Državama. Italija i Njemačka stoje bliže Baroqueu, Medieval-Renaissanceu i Early Romanticu, a Rusija i Mađarska su više nagnute prema kasnijim romantičarskim razdobljima.
"""
        )
    ],
    29: [
        md_cell(
            """
Uzeo sam SPY jer dobro predstavlja široko američko tržište. Već na grafu log-prinosa se vidi da oscilira oko stabilne razine i da nema isti trend kao sam niz cijena.
"""
        ),
    ],
    32: [
        md_cell(
            """
ARMA(1,0) i ARMA(0,1) imaju mrvicu bolji AIC, ali ARMA(0,0) je već prošao provjeru reziduala i najmanje je složen. Zato ga biram kao najpraktičniji model za ovaj niz. To je dosta tipično za tjedne tržišne prinose, gdje linearna autokorelacija često bude vrlo slaba.
"""
        )
    ],
}


CODE_BY_INDEX = {
    3: SETUP_CODE,
    5: TASK_1A_CODE,
    7: TASK_1B_CODE,
    9: TASK_1C_CODE,
    11: TASK_2A_CODE,
    13: TASK_2B_CODE,
    15: TASK_2C_CODE,
    17: TASK_2D_CODE,
    19: TASK_2E_CODE,
    21: TASK_3A_CODE,
    23: TASK_3B_CODE,
    25: TASK_3C_CODE,
    27: TASK_3D_CODE,
    29: TASK_4A_CODE,
    32: TASK_4C_CODE,
}


def remove_generated_cells(cells):
    return [cell for cell in cells if not cell.metadata.get(GENERATED_FLAG)]


def insert_after_markdown(cells, marker, new_cells):
    for i, cell in enumerate(cells):
        if cell.cell_type == "markdown" and marker in cell.source:
            cells[i + 1:i + 1] = new_cells
            return
    raise ValueError(f"Marker not found: {marker}")


def main():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nb.cells = remove_generated_cells(nb.cells)

    for index, source in CODE_BY_INDEX.items():
        nb.cells[index].source = source.strip("\n")
        nb.cells[index].outputs = []
        nb.cells[index].execution_count = None

    for index in sorted(ADDITIONS.keys(), reverse=True):
        nb.cells[index + 1:index + 1] = ADDITIONS[index]

    insert_after_markdown(
        nb.cells,
        "uzoračku autokorelacijsku funkciju",
        [
            code_cell(TASK_4B_CODE),
            md_cell(
                """
ACF cijena pada sporo i dugo ostaje visok, što je tipično za nestacionaran niz. Kod log-prinosa autokorelacije brzo oslabe pa ih mogu tretirati kao znatno bliže stacionarnom nizu.
"""
            ),
        ],
    )

    nbformat.write(nb, NOTEBOOK_PATH)


if __name__ == "__main__":
    main()
