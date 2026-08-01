import nbformat as nbf
from pathlib import Path


CODE_CELLS = {
    2: '''import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from factor_analyzer.rotator import Rotator
from IPython.display import display
from scipy import stats
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

SEED = 42
rng = np.random.default_rng(SEED)

warnings.filterwarnings("ignore", category=FutureWarning)
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
pd.set_option("display.max_columns", 30)
sns.set_theme(style="whitegrid", context="notebook")


def ellipse_from_cov(mean, cov, radius_sq, n_points=400):
    eigvals, eigvecs = np.linalg.eigh(cov)
    if np.any(eigvals < -1e-10):
        raise ValueError("Matrica kovarijance nije pozitivno semidefinitna.")
    eigvals = np.clip(eigvals, 0, None)
    angles = np.linspace(0, 2 * np.pi, n_points)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    transform = eigvecs @ np.diag(np.sqrt(eigvals * radius_sq))
    return circle @ transform.T + mean


def hotelling_t2_statistic(X, mu0):
    X = np.asarray(X)
    mu0 = np.asarray(mu0)
    n, p = X.shape
    xbar = X.mean(axis=0)
    S = np.cov(X, rowvar=False, ddof=1)
    diff = xbar - mu0
    t2 = n * diff @ np.linalg.inv(S) @ diff
    return t2, xbar, S


def hotelling_t2_test(X, mu0, alpha=0.05):
    X = np.asarray(X)
    n, p = X.shape
    t2, xbar, S = hotelling_t2_statistic(X, mu0)
    f_stat = (n - p) * t2 / (p * (n - 1))
    f_crit = stats.f.ppf(1 - alpha, p, n - p)
    p_value = 1 - stats.f.cdf(f_stat, p, n - p)
    return {
        "T2": t2,
        "F": f_stat,
        "F_crit": f_crit,
        "p_value": p_value,
        "reject": f_stat > f_crit,
        "xbar": xbar,
        "S": S,
    }


def simultaneous_interval(xbar, S, a, critical, n):
    a = np.asarray(a)
    center = a @ xbar
    half_width = np.sqrt(critical * (a @ S @ a) / n)
    return center - half_width, center + half_width


def update_running_stats(mean, M2, count, batch):
    batch = np.asarray(batch)
    if batch.ndim == 1:
        batch = batch[:, None]
    n_batch = batch.shape[0]
    batch_mean = batch.mean(axis=0)
    centered = batch - batch_mean
    batch_M2 = centered.T @ centered
    if count == 0:
        return batch_mean, batch_M2, n_batch
    delta = batch_mean - mean
    total = count + n_batch
    new_mean = mean + delta * n_batch / total
    new_M2 = M2 + batch_M2 + np.outer(delta, delta) * count * n_batch / total
    return new_mean, new_M2, total


def principal_factor_solution(data, n_factors, variable_names):
    corr = np.corrcoef(data, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    loadings = eigvecs[:, :n_factors] * np.sqrt(np.clip(eigvals[:n_factors], 0, None))
    communalities = (loadings ** 2).sum(axis=1)
    uniquenesses = np.clip(1 - communalities, 0, None)
    return {
        "corr": corr,
        "eigvals": eigvals,
        "loadings": pd.DataFrame(loadings, index=variable_names, columns=[f"F{i}" for i in range(1, n_factors + 1)]),
        "communalities": pd.Series(communalities, index=variable_names),
        "uniquenesses": pd.Series(uniquenesses, index=variable_names),
    }''',
    6: '''X_sample = np.array([
    [12, 5, 3],
    [8, 3, 7],
    [9, 2, 4],
    [7, 2, 5],
], dtype=float)

columns = ["X1", "X2", "X3"]
X_df = pd.DataFrame(X_sample, columns=columns)

xbar_sample = X_df.mean()
S_sample = X_df.cov()
R_sample = X_df.corr()

print("Uzorački vektor srednjih vrijednosti:")
display(xbar_sample.to_frame(name="sredina").T)

print("Uzoračka matrica kovarijance:")
display(S_sample)

print("Uzoračka matrica korelacije:")
display(R_sample)

''',
    8: '''fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(X_df["X1"], X_df["X2"], s=70, color="#1f77b4")
for idx, row in X_df.iterrows():
    axes[0].annotate(f"x{idx + 1}", (row["X1"], row["X2"]), xytext=(5, 5), textcoords="offset points")
axes[0].set_title("Raspršenje X1 i X2")
axes[0].set_xlabel("X1")
axes[0].set_ylabel("X2")

axes[1].scatter(X_df["X1"], X_df["X3"], s=70, color="#d62728")
for idx, row in X_df.iterrows():
    axes[1].annotate(f"x{idx + 1}", (row["X1"], row["X3"]), xytext=(5, 5), textcoords="offset points")
axes[1].set_title("Raspršenje X1 i X3")
axes[1].set_xlabel("X1")
axes[1].set_ylabel("X3")

plt.tight_layout()
plt.show()

cov_12 = S_sample.loc["X1", "X2"]
cov_13 = S_sample.loc["X1", "X3"]
corr_12 = R_sample.loc["X1", "X2"]
corr_13 = R_sample.loc["X1", "X3"]

print(f"Kovarijanca(X1, X2) = {cov_12:.4f}, korelacija(X1, X2) = {corr_12:.4f}")
print(f"Kovarijanca(X1, X3) = {cov_13:.4f}, korelacija(X1, X3) = {corr_13:.4f}")
''',
    10: '''x1 = X_sample[0]
x4 = X_sample[3]
diff = x1 - x4
S_inv = np.linalg.inv(S_sample.to_numpy())

mahalanobis = np.sqrt(diff @ S_inv @ diff)
euclidean = np.linalg.norm(diff)

print(f"Mahalanobisova udaljenost d(x1, x4) = {mahalanobis:.4f}")
print(f"Euklidska udaljenost ||x1 - x4|| = {euclidean:.4f}")
''',
    12: '''deviation_vectors = X_df - xbar_sample
lengths = np.sqrt((deviation_vectors ** 2).sum(axis=0))
std_sample = X_df.std(ddof=1)

comparison = pd.DataFrame({
    "duljina_devijacija": lengths,
    "std": std_sample,
    "sqrt(n-1) * std": np.sqrt(len(X_df) - 1) * std_sample,
})

display(deviation_vectors)
display(comparison)''',
    14: '''D = deviation_vectors.to_numpy()
S_reconstructed = pd.DataFrame(D.T @ D / (len(X_df) - 1), index=columns, columns=columns)
std_diag = np.sqrt(np.diag(S_reconstructed))
R_reconstructed = pd.DataFrame(
    np.diag(1 / std_diag) @ S_reconstructed.to_numpy() @ np.diag(1 / std_diag),
    index=columns,
    columns=columns,
)

display(S_reconstructed)
display(R_reconstructed)

print("Jesu li rekonstruirane matrice jednake originalnima?")
print("Kovarijanca:", np.allclose(S_reconstructed, S_sample))
print("Korelacija:", np.allclose(R_reconstructed, R_sample))''',
    16: '''generalized_variance = np.linalg.det(S_sample.to_numpy())

# U oznaci nove varijable ima nejasnoće pa dodajem novu varijablu kao X1 + X2.
X_augmented = X_df.copy()
X_augmented["X4 = X1 + X2"] = X_augmented["X1"] + X_augmented["X2"]
S_augmented = X_augmented.cov()
generalized_variance_augmented = np.linalg.det(S_augmented.to_numpy())

print(f"Generalizirana varijanca originalnog uzorka |S| = {generalized_variance:.4f}")
print(f"Generalizirana varijanca nakon dodavanja linearno ovisne varijable = {generalized_variance_augmented:.4f}")''',
    18: '''X_without_last = X_df.iloc[:-1].copy()
S_without_last = X_without_last.cov()
eigvals_without_last = np.linalg.eigvalsh(S_without_last.to_numpy())
generalized_variance_without_last = np.linalg.det(S_without_last.to_numpy())

print("Matrica kovarijance nakon izbacivanja zadnje opservacije:")
display(S_without_last)

print(f"Generalizirana varijanca = {generalized_variance_without_last:.8f}")
print("Svojstvene vrijednosti:", np.round(eigvals_without_last, 6))''',
    21: '''mu_mvn = np.array([2.0, 3.0])
Sigma_mvn = np.array([
    [10.0 ** 2, 6.0 ** 2],
    [6.0 ** 2, 6.0 ** 2],
])

X_mvn = rng.multivariate_normal(mu_mvn, Sigma_mvn, size=1000)
X_mvn_df = pd.DataFrame(X_mvn, columns=["X1", "X2"])

print("Procijenjena sredina iz uzorka:")
display(X_mvn_df.mean().to_frame(name="procjena").T)
print("Procijenjena kovarijancijska matrica iz uzorka:")
display(X_mvn_df.cov())''',
    23: '''c2_values = [1.0, 2.5, 5.991, 9.210]
colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(X_mvn[:, 0], X_mvn[:, 1], s=16, alpha=0.35, color="#4c72b0", label="uzorak")

for c2, color in zip(c2_values, colors):
    ellipse = ellipse_from_cov(mu_mvn, Sigma_mvn, c2)
    ax.plot(ellipse[:, 0], ellipse[:, 1], color=color, linewidth=2, label=f"c² = {c2}")

ax.scatter(*mu_mvn, color="black", s=90, marker="x", linewidths=2, label="središte μ")
ax.set_title("Uzorak iz MVN razdiobe i elipse jednake udaljenosti")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_aspect("equal", adjustable="box")
ax.legend()
plt.show()''',
    25: '''Sigma_1 = np.array([[10.0 ** 2, 6.0 ** 2], [6.0 ** 2, 10.0 ** 2]])
Sigma_2 = np.array([[10.0 ** 2, 7.0 ** 2], [7.0 ** 2, 6.0 ** 2]])
Sigma_3 = np.array([[10.0 ** 2, 8.0 ** 2], [8.0 ** 2, 6.0 ** 2]])
Sigma_candidates = {
    "Σ1": Sigma_1,
    "Σ2": Sigma_2,
    "Σ3": Sigma_3,
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, Sigma_i) in zip(axes, Sigma_candidates.items()):
    eigvals = np.linalg.eigvalsh(Sigma_i)
    determinant = np.linalg.det(Sigma_i)
    if np.all(eigvals >= 0):
        sample = rng.multivariate_normal(mu_mvn, Sigma_i, size=1000)
        ax.scatter(sample[:, 0], sample[:, 1], s=12, alpha=0.3, color="#4c72b0")
        for c2 in [2.5, 5.991]:
            ellipse = ellipse_from_cov(mu_mvn, Sigma_i, c2)
            ax.plot(ellipse[:, 0], ellipse[:, 1], linewidth=2)
        ax.set_title(f"{name}: valjana kovarijanca")
        ax.set_aspect("equal", adjustable="box")
    else:
        ax.axis("off")
        ax.text(
            0.5,
            0.55,
            f"{name} nije valjana kovarijancijska matrica",
            ha="center",
            va="center",
            fontsize=12,
        )
        ax.text(
            0.5,
            0.38,
            f"det = {determinant:.2f}\\nλ = {np.round(eigvals, 3)}",
            ha="center",
            va="center",
            fontsize=11,
        )
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")

plt.tight_layout()
plt.show()

for name, Sigma_i in Sigma_candidates.items():
    print(f"{name}: det = {np.linalg.det(Sigma_i):.2f}, svojstvene vrijednosti = {np.round(np.linalg.eigvalsh(Sigma_i), 4)}")
''',
    27: '''mu_r = mu_mvn - mu_mvn
Sigma_r = Sigma_1 + Sigma_2

print("Populacijski parametri slučajnog vektora X_r = X_1 - X_2:")
print("μ_r =", mu_r)
print("Σ_r =")
display(pd.DataFrame(Sigma_r, index=["r1", "r2"], columns=["r1", "r2"]))''',
    29: '''n_large = 10_000_000
chunk_size = 250_000
running_mean = np.zeros(2)
running_M2 = np.zeros((2, 2))
running_n = 0

for start in range(0, n_large, chunk_size):
    current = min(chunk_size, n_large - start)
    x1_chunk = rng.multivariate_normal(mu_mvn, Sigma_1, size=current)
    x2_chunk = rng.multivariate_normal(mu_mvn, Sigma_2, size=current)
    xr_chunk = x1_chunk - x2_chunk
    running_mean, running_M2, running_n = update_running_stats(running_mean, running_M2, running_n, xr_chunk)

Sigma_r_est = running_M2 / (running_n - 1)

print(f"Procjena na temelju n = {n_large:,} simuliranih razlika:")
display(pd.DataFrame({
    "teorija": mu_r,
    "procjena": running_mean,
}, index=["r1", "r2"]).T)

print("Teorijska i procijenjena kovarijanca:")
display(pd.concat(
    {
        "teorija": pd.DataFrame(Sigma_r, index=["r1", "r2"], columns=["r1", "r2"]),
        "procjena": pd.DataFrame(Sigma_r_est, index=["r1", "r2"], columns=["r1", "r2"]),
    },
    axis=1,
))''',
    31: '''K = 100_000
n_small = 100
batch_size = 5_000
mean_means = np.zeros(2)
M2_means = np.zeros((2, 2))
count_means = 0

for start in range(0, K, batch_size):
    current = min(batch_size, K - start)
    x1_batch = rng.multivariate_normal(mu_mvn, Sigma_1, size=(current, n_small))
    x2_batch = rng.multivariate_normal(mu_mvn, Sigma_2, size=(current, n_small))
    xr_bar_batch = x1_batch.mean(axis=1) - x2_batch.mean(axis=1)
    mean_means, M2_means, count_means = update_running_stats(mean_means, M2_means, count_means, xr_bar_batch)

Sigma_means_est = M2_means / (count_means - 1)
Sigma_means_theory = Sigma_r / n_small

print(f"Procjena distribucije uzoračke sredine iz K = {K:,} uzoraka veličine n = {n_small}:")
display(pd.DataFrame({
    "teorija": mu_r,
    "procjena": mean_means,
}, index=["r1", "r2"]).T)

display(pd.concat(
    {
        "teorija": pd.DataFrame(Sigma_means_theory, index=["r1", "r2"], columns=["r1", "r2"]),
        "procjena": pd.DataFrame(Sigma_means_est, index=["r1", "r2"], columns=["r1", "r2"]),
    },
    axis=1,
))''',
    34: '''mu_inf = np.array([2.0, 3.0])
Sigma_inf = np.array([
    [10.0 ** 2, 7.0 ** 2],
    [7.0 ** 2, 6.0 ** 2],
])

X_inf = rng.multivariate_normal(mu_inf, Sigma_inf, size=1000)
X_inf_df = pd.DataFrame(X_inf, columns=["X1", "X2"])

display(X_inf_df.describe().T[["mean", "std", "min", "max"]])''',
    36: '''def hotelling_T2(X, mu0):
    X = np.asarray(X)
    mu0 = np.asarray(mu0)
    n, p = X.shape
    xbar = X.mean(axis=0)
    S = np.cov(X, rowvar=False, ddof=1)
    diff = xbar - mu0
    return n * diff @ np.linalg.inv(S) @ diff


test_value_example = hotelling_T2(X_inf, mu_inf)
print(f"T² = {test_value_example:.4f}")''',
    38: '''alpha = 0.05
hotelling_result = hotelling_t2_test(X_inf, mu_inf, alpha=alpha)

print(f"T² statistika = {hotelling_result['T2']:.4f}")
print(f"Pripadni F-statistic = {hotelling_result['F']:.4f}")
print(f"Kritična vrijednost F-razdiobe = {hotelling_result['F_crit']:.4f}")
print(f"p-vrijednost = {hotelling_result['p_value']:.4f}")

if hotelling_result["reject"]:
    print("Na razini značajnosti 0.05 odbacujem H0.")
else:
    print("Na razini značajnosti 0.05 nemam dovoljno dokaza za odbacivanje H0.")''',
    40: '''n_inf, p_inf = X_inf.shape
critical_t2 = p_inf * (n_inf - 1) / (n_inf - p_inf) * stats.f.ppf(1 - alpha, p_inf, n_inf - p_inf)
ellipse_mu = ellipse_from_cov(hotelling_result["xbar"], hotelling_result["S"] / n_inf, critical_t2)

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(ellipse_mu[:, 0], ellipse_mu[:, 1], color="#d62728", linewidth=2, label="95% područje pouzdanosti")
ax.scatter(*hotelling_result["xbar"], color="#1f77b4", s=70, label="uzoračka sredina")
ax.scatter(*mu_inf, color="black", marker="x", s=90, linewidths=2, label="prava sredina")
ax.set_title("95%-tno područje pouzdanosti za μ")
ax.set_xlabel("μ1")
ax.set_ylabel("μ2")
ax.set_aspect("equal", adjustable="box")
ax.legend()
plt.show()

inside = ((mu_inf - hotelling_result["xbar"]) @ np.linalg.inv(hotelling_result["S"] / n_inf) @ (mu_inf - hotelling_result["xbar"])) <= critical_t2
print(f"Je li prava sredina unutar elipse? {inside}")''',
    42: '''xbar_inf = hotelling_result["xbar"]
S_inf = hotelling_result["S"]

intervals_t2 = pd.DataFrame(
    {
        "donja": [
            simultaneous_interval(xbar_inf, S_inf, np.array([1, 0]), critical_t2, n_inf)[0],
            simultaneous_interval(xbar_inf, S_inf, np.array([0, 1]), critical_t2, n_inf)[0],
            simultaneous_interval(xbar_inf, S_inf, np.array([-1, 1]), critical_t2, n_inf)[0],
        ],
        "gornja": [
            simultaneous_interval(xbar_inf, S_inf, np.array([1, 0]), critical_t2, n_inf)[1],
            simultaneous_interval(xbar_inf, S_inf, np.array([0, 1]), critical_t2, n_inf)[1],
            simultaneous_interval(xbar_inf, S_inf, np.array([-1, 1]), critical_t2, n_inf)[1],
        ],
    },
    index=["μ1", "μ2", "μ2 - μ1"],
)

display(intervals_t2)''',
    44: '''t_crit = stats.t.ppf(1 - alpha / 2, n_inf - 1)
t_crit_bonf = stats.t.ppf(1 - alpha / (2 * p_inf), n_inf - 1)
std_errors = np.sqrt(np.diag(S_inf) / n_inf)

intervals_compare = pd.DataFrame(
    {
        "T2_donja": intervals_t2.loc[["μ1", "μ2"], "donja"].values,
        "T2_gornja": intervals_t2.loc[["μ1", "μ2"], "gornja"].values,
        "t_donja": xbar_inf - t_crit * std_errors,
        "t_gornja": xbar_inf + t_crit * std_errors,
        "Bonf_donja": xbar_inf - t_crit_bonf * std_errors,
        "Bonf_gornja": xbar_inf + t_crit_bonf * std_errors,
    },
    index=["μ1", "μ2"],
)

display(intervals_compare)''',
    46: '''chi2_crit = stats.chi2.ppf(1 - alpha, p_inf)
intervals_chi = pd.DataFrame(
    {
        "chi_donja": xbar_inf - np.sqrt(chi2_crit) * std_errors,
        "chi_gornja": xbar_inf + np.sqrt(chi2_crit) * std_errors,
    },
    index=["μ1", "μ2"],
)

display(pd.concat([intervals_compare, intervals_chi], axis=1))''',
    50: '''prices_path = Path("ETFprices.csv")
if not prices_path.exists():
    prices_path = Path("lab_1/ETFprices.csv")
prices_df = pd.read_csv(prices_path, parse_dates=["Date"])

print("Osnovna provjera ulaznih podataka:")
print(f"Dimenzije tablice: {prices_df.shape}")
print(f"Broj duplikata datuma: {prices_df['Date'].duplicated().sum()}")
print(f"Broj nedostajućih vrijednosti: {int(prices_df.isna().sum().sum())}")
print(f"Jesu li datumi sortirani uzlazno? {prices_df['Date'].is_monotonic_increasing}")

returns_df = prices_df.set_index("Date").pct_change().dropna()
asset_names = returns_df.columns.tolist()

fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(
    returns_df.corr(),
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    annot=False,
    square=True,
    ax=ax,
)
ax.set_title("Matrica korelacije tjednih povrata ETF-ova")
plt.tight_layout()
plt.show()

corr_matrix = returns_df.corr()
upper = corr_matrix.where(np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)).stack()
lowest_pairs = upper.nsmallest(5)
highest_pairs = upper.nlargest(5)

print("Najnegativnije korelacije:")
display(lowest_pairs.to_frame(name="korelacija"))
print("Najpozitivnije korelacije:")
display(highest_pairs.to_frame(name="korelacija"))
''',
    53: '''scaler_pca = StandardScaler()
returns_std = scaler_pca.fit_transform(returns_df)

pca_model = PCA()
pca_model.fit(returns_std)

explained = pca_model.explained_variance_ratio_
eigenvalues = pca_model.explained_variance_
cumulative = explained.cumsum()
kaiser_components = int((eigenvalues > 1).sum())
components_80 = int(np.argmax(cumulative >= 0.80) + 1)
selected_components = kaiser_components

pca_summary = pd.DataFrame({
    "svojstvena_vrijednost": eigenvalues,
    "udio_varijance": explained,
    "kumulativno": cumulative,
}, index=[f"PC{i}" for i in range(1, len(eigenvalues) + 1)])

display(pca_summary.head(10))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(range(1, len(eigenvalues) + 1), eigenvalues, marker="o")
axes[0].axhline(1, color="red", linestyle="--", linewidth=1)
axes[0].set_title("Scree plot svojstvenih vrijednosti")
axes[0].set_xlabel("Komponenta")
axes[0].set_ylabel("Svojstvena vrijednost")

axes[1].plot(range(1, len(cumulative) + 1), cumulative, marker="o")
axes[1].axhline(0.80, color="green", linestyle="--", linewidth=1)
axes[1].set_title("Kumulativno objašnjena varijanca")
axes[1].set_xlabel("Broj komponenti")
axes[1].set_ylabel("Kumulativni udio")

plt.tight_layout()
plt.show()

print(f"Kaiserovo pravilo predlaže {kaiser_components} komponenti.")
print(f"Za barem 80% objašnjene varijance trebalo bi uzeti {components_80} komponenti.")
print(f"Kao radni broj komponenti uzimam {selected_components}.")''',
    55: '''component_count_to_plot = min(max(selected_components, 3), 4)
loadings = pd.DataFrame(
    pca_model.components_[:component_count_to_plot].T,
    index=asset_names,
    columns=[f"PC{i}" for i in range(1, component_count_to_plot + 1)],
)

fig, axes = plt.subplots(component_count_to_plot, 1, figsize=(14, 3.2 * component_count_to_plot), sharex=True)
if component_count_to_plot == 1:
    axes = [axes]

for i, ax in enumerate(axes, start=1):
    loadings[f"PC{i}"].sort_values().plot(kind="bar", ax=ax, color="#4c72b0")
    ax.set_title(f"Koeficijenti komponente PC{i}")
    ax.set_ylabel("koeficijent")

plt.tight_layout()
plt.show()''',
    57: '''pc12_loadings = pd.DataFrame(
    {
        "PC1": pca_model.components_[0],
        "PC2": pca_model.components_[1],
    },
    index=asset_names,
)

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(pc12_loadings["PC1"], pc12_loadings["PC2"], s=80, color="#1f77b4")
for label, row in pc12_loadings.iterrows():
    ax.annotate(label, (row["PC1"], row["PC2"]), xytext=(5, 4), textcoords="offset points")
ax.axhline(0, color="grey", linewidth=1)
ax.axvline(0, color="grey", linewidth=1)
ax.set_title("Koeficijenti ETF-ova na prve dvije glavne komponente")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
plt.tight_layout()
plt.show()''',
    60: '''principal_factor = principal_factor_solution(returns_std, 3, asset_names)
factor_eigvals = principal_factor["eigvals"]
selected_factors = int((factor_eigvals > 1).sum())

principal_factor = principal_factor_solution(returns_std, selected_factors, asset_names)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, len(factor_eigvals) + 1), factor_eigvals, marker="o")
ax.axhline(1, color="red", linestyle="--", linewidth=1)
ax.set_title("Scree plot za izbor broja faktora")
ax.set_xlabel("Faktor")
ax.set_ylabel("Svojstvena vrijednost")
plt.tight_layout()
plt.show()

principal_loadings = principal_factor["loadings"]
principal_uniqueness = principal_factor["uniquenesses"]

fa_ml = FactorAnalysis(n_components=selected_factors, random_state=SEED)
fa_ml.fit(returns_std)
ml_loadings = pd.DataFrame(
    fa_ml.components_.T,
    index=asset_names,
    columns=[f"F{i}" for i in range(1, selected_factors + 1)],
)
ml_uniqueness = pd.Series(fa_ml.noise_variance_, index=asset_names)

uniqueness_compare = pd.DataFrame(
    {
        "principal": principal_uniqueness,
        "ml": ml_uniqueness,
    },
    index=asset_names,
)

ax = uniqueness_compare.plot(kind="bar", figsize=(14, 5))
ax.set_title("Specifične varijance: metoda glavnih komponenti vs. najveća izglednost")
ax.set_ylabel("specifična varijanca")
plt.tight_layout()
plt.show()

print(f"Po Kaiserovu pravilu uzimam {selected_factors} faktora.")
display(uniqueness_compare.sort_index())
print("Procijenjena opterećenja principal metode:")
display(principal_loadings)
print("Procijenjena opterećenja ML metode:")
display(ml_loadings)''',
    62: '''rotator = Rotator(method="varimax")
loadings_varimax = pd.DataFrame(
    rotator.fit_transform(principal_loadings.to_numpy()),
    index=asset_names,
    columns=principal_loadings.columns,
)

first_factor_compare = pd.DataFrame(
    {
        "bez_rotacije": principal_loadings.iloc[:, 0],
        "varimax": loadings_varimax.iloc[:, 0],
    },
    index=asset_names,
).sort_values("bez_rotacije")

ax = first_factor_compare.plot(kind="bar", figsize=(14, 5))
ax.set_title("Prvi faktor prije i poslije varimax rotacije")
ax.set_ylabel("koeficijent faktora")
plt.tight_layout()
plt.show()''',
    64: '''fa_2 = principal_factor_solution(returns_std, 2, asset_names)
fa_3 = principal_factor_solution(returns_std, 3, asset_names)

uniqueness_23 = pd.DataFrame(
    {
        "2 faktora": fa_2["uniquenesses"],
        "3 faktora": fa_3["uniquenesses"],
    },
    index=asset_names,
)

ax = uniqueness_23.plot(kind="bar", figsize=(14, 5))
ax.set_title("Usporedba specifičnih varijanci za 2 i 3 faktora")
ax.set_ylabel("specifična varijanca")
plt.tight_layout()
plt.show()''',
    67: '''y_vars_manual = ["SPY", "IWM"]
x_vars_manual = ["XLF", "XLK"]

Y_manual = returns_df[y_vars_manual].to_numpy()
X_manual = returns_df[x_vars_manual].to_numpy()
X_design = np.column_stack([np.ones(len(X_manual)), X_manual])

B_hat = np.linalg.inv(X_design.T @ X_design) @ X_design.T @ Y_manual
B_hat_df = pd.DataFrame(B_hat, index=["intercept", *x_vars_manual], columns=y_vars_manual)

display(B_hat_df)''',
    69: '''lr_model = LinearRegression(fit_intercept=True)
lr_model.fit(X_manual, Y_manual)

B_sklearn = pd.DataFrame(
    np.vstack([lr_model.intercept_, lr_model.coef_.T]),
    index=["intercept", *x_vars_manual],
    columns=y_vars_manual,
)

display(B_sklearn)

print("Razlika između ručnog rješenja i ugrađene funkcije:")
display((B_hat_df - B_sklearn).abs())''',
    71: '''y_vars_multi = ["AGG", "GLD", "SPY"]
x_vars_multi = [col for col in asset_names if col not in y_vars_multi]

significance_tables = {}

for target in y_vars_multi:
    model = sm.OLS(returns_df[target], sm.add_constant(returns_df[x_vars_multi])).fit()
    table = pd.DataFrame({
        "coef": model.params,
        "t": model.tvalues,
        "p_value": model.pvalues,
        "signifikantno_5%": model.pvalues < 0.05,
    })
    significance_tables[target] = table.sort_values("p_value")
    print(f"Rezultati za zavisnu varijablu {target}:")
    display(significance_tables[target])
    print(f"R² = {model.rsquared:.4f}, prilagođeni R² = {model.rsquared_adj:.4f}")
    print("-" * 80)
''',
    74: '''group_1 = ["AGG", "LQD", "TIP", "GLD", "USO", "IJH", "SPY", "XLF", "IYR"]
group_2 = ["IEF", "SHY", "TLT", "DBC", "XLE", "IWM", "VTV", "XLK", "VNQ"]

X_cca_raw = returns_df[group_1]
Y_cca_raw = returns_df[group_2]

scaler_x = StandardScaler()
scaler_y = StandardScaler()
X_cca = scaler_x.fit_transform(X_cca_raw)
Y_cca = scaler_y.fit_transform(Y_cca_raw)''',
    76: '''cca_model = CCA(n_components=min(len(group_1), len(group_2)), max_iter=5000)
cca_model.fit(X_cca, Y_cca)
U_scores, V_scores = cca_model.transform(X_cca, Y_cca)
canonical_corrs = [np.corrcoef(U_scores[:, i], V_scores[:, i])[0, 1] for i in range(U_scores.shape[1])]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, len(canonical_corrs) + 1), canonical_corrs, marker="o")
ax.set_title("Scree plot kanoničkih korelacija")
ax.set_xlabel("Kanonički par")
ax.set_ylabel("Korelacija")
plt.tight_layout()
plt.show()

display(pd.DataFrame({"kanonička_korelacija": canonical_corrs}, index=[f"par_{i}" for i in range(1, len(canonical_corrs) + 1)]))
''',
    78: '''fig, ax = plt.subplots(figsize=(7, 6))
sns.regplot(x=U_scores[:, 0], y=V_scores[:, 0], scatter_kws={"s": 22, "alpha": 0.45}, line_kws={"color": "red"}, ax=ax)
ax.set_title("Prvi kanonički par")
ax.set_xlabel("U1")
ax.set_ylabel("V1")
plt.tight_layout()
plt.show()

print(f"Korelacija prvog para = {canonical_corrs[0]:.4f}")''',
    80: '''fig, ax = plt.subplots(figsize=(7, 6))
sns.regplot(x=U_scores[:, 4], y=V_scores[:, 4], scatter_kws={"s": 22, "alpha": 0.45}, line_kws={"color": "red"}, ax=ax)
ax.set_title("Peti kanonički par")
ax.set_xlabel("U5")
ax.set_ylabel("V5")
plt.tight_layout()
plt.show()

print(f"Korelacija petog para = {canonical_corrs[4]:.4f}")''',
    82: '''first_pair_weights = pd.concat(
    {
        "prvi_skup": pd.Series(cca_model.x_weights_[:, 0], index=group_1),
        "drugi_skup": pd.Series(cca_model.y_weights_[:, 0], index=group_2),
    },
    axis=1,
)

display(first_pair_weights)
''',
    84: '''structure_x = pd.DataFrame(index=group_1)
structure_y = pd.DataFrame(index=group_2)

for i in range(3):
    structure_x[f"U{i + 1}"] = [np.corrcoef(X_cca[:, j], U_scores[:, i])[0, 1] for j in range(X_cca.shape[1])]
    structure_y[f"V{i + 1}"] = [np.corrcoef(Y_cca[:, j], V_scores[:, i])[0, 1] for j in range(Y_cca.shape[1])]

fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharey="row")

for i in range(3):
    structure_x.iloc[:, i].sort_values().plot(kind="bar", ax=axes[0, i], color="#4c72b0")
    axes[0, i].set_title(f"Prvi skup i U{i + 1}")
    axes[0, i].set_ylabel("korelacija")

    structure_y.iloc[:, i].sort_values().plot(kind="bar", ax=axes[1, i], color="#dd8452")
    axes[1, i].set_title(f"Drugi skup i V{i + 1}")
    axes[1, i].set_ylabel("korelacija")

plt.tight_layout()
plt.show()

display(structure_x)
display(structure_y)''',
}


MARKDOWN_AFTER = {
    18: """Tu se vidi da `X1` i `X2` rastu zajedno, dok `X3` ide suprotno od `X1`. Kad dodam linearnu kombinaciju postojećih varijabli, determinant pada na nulu jer nema nove informacije.""",
    31: """Na elipsama se dobro vidi smjer kovarijance. Kod uzoračke sredine raspršenje je manje, što se poklapa s faktorom `1/n` u kovarijanciji.""",
    53: """Na korelacijskoj matrici se već odvajaju dionički, obveznički i robni ETF-ovi.""",
    64: """Faktorska analiza ovdje daje sličnu sliku kao PCA. Veća specifična varijanca znači da se fond slabije objašnjava zajedničkim faktorima.""",
    71: """Ručno i ugrađeno rješenje regresije praktično se poklapaju. U većem modelu se vidi da je `SPY` najlakše objasniti ostalim ETF-ovima.""",
    84: """Kod CCA prvi par nosi najveći dio zajedničke informacije. Iz strukturnih korelacija se najlakše vidi koji fondovi ga najviše određuju.""",
}

LEGACY_MARKDOWNS = {
    "#### Bilješka uz rješenje\n\nU postojećim tekstualnim ćelijama ostavio sam originalne upute netaknute. Nova objašnjenja dodajem samo tamo gdje pomažu pratiti logiku računa, interpretirati rezultate ili ukratko obrazložiti neku diskutabilnu odluku.",
    "U prvom dijelu vrijedi zapamtiti dvije stvari. Prvo, iz scatter plotova i korelacijske matrice odmah se vidi da su `X1` i `X2` pozitivno povezane, dok je veza između `X1` i `X3` negativna. Drugo, generalizirana varijanca pada na nulu čim uvedemo linearnu ovisnost među varijablama ili ostavimo premalo nezavisne informacije u uzorku.",
    "Ovdje je važna geometrijska interpretacija. Elipse predstavljaju skupove točaka jednake Mahalanobisove udaljenosti, a simulacije za velike uzorke potvrđuju teorijske parametre. Kad prijeđemo s pojedinačnih opservacija na uzoračku sredinu, kovarijancija se smanjuje za faktor `1/n`, pa se i raspršenje osjetno sužava.",
    "Hotellingov test ne odbacuje nul-hipotezu, što je razumno jer je uzorak generiran upravo iz modela sa sredinom `[2, 3]`. Kod intervala se vidi standardan odnos: obični `t`-intervali su najuži, Bonferroni je malo konzervativniji, a `T²` intervali koriste punu multivarijatnu strukturu pa su najoprezniji.",
    "#### Napomena o podatcima\n\nOd ove točke nadalje svuda koristim **tjedne povrate**, a ne razine cijena. To je prirodniji izbor za usporedbu dinamike fondova, procjenu rizika i sve kasnije multivarijatne metode.",
    "Na korelacijskoj matrici povrata već se vidi nekoliko prirodnih grupa. Dionički ETF-ovi tvore jak pozitivno povezan blok, obveznice imaju drukčiju dinamiku, a roba i energija često odstupaju od općeg tržišnog kretanja. To se kasnije lijepo potvrdi i u PCA, faktorskoj analizi i CCA.",
    "Prva glavna komponenta ovdje uglavnom skuplja zajednički tržišni faktor, posebno kroz dioničke fondove. Sljedeće komponente služe više za razdvajanje obveznica, robe i pojedinih sektora, pa PCA u ovom skupu nije samo tehnička redukcija dimenzionalnosti nego i koristan alat za interpretaciju.",
    "Faktorska analiza daje sličnu sliku kao PCA, ali u obliku koji je često lakše čitati kroz zajedničke i specifične varijance. ETF-ovi s većom specifičnom varijancom slabije ovise o zajedničkim faktorima, a varimax rotacija pomaže da opterećenja budu jasnije raspoređena po grupama instrumenata.",
    "U regresijskom dijelu je važno da se ručni izračun i ugrađena funkcija praktično potpuno poklapaju. Kod većeg modela se vidi da `SPY` vrlo dobro reagira na ostale ETF-ove, dok su `AGG` i posebno `GLD` pod jačim utjecajem vlastitih, specifičnih izvora kretanja.",
    "Kod kanoničke korelacijske analize prvi par nosi najveći dio zajedničke informacije između dvaju skupova ETF-ova, a kasniji parovi su sve slabiji. Za interpretaciju su posebno korisne strukturne korelacije, jer preko njih najjasnije vidimo koji originalni fondovi najviše grade pojedinu kanoničku varijablu.",
    "Ovdje nisam odbacio nul-hipotezu. To ima smisla jer je uzorak generiran iz modela sa sredinom `[2, 3]`. Kod intervala se vidi da su obični `t`-intervali najuži, a `T²` najširi.",
    "Dalje koristim tjedne povrate, a ne cijene. To je prikladnije za usporedbu dinamike i rizika između fondova.",
    "Odavde nadalje radim s tjednim povratima, ne s cijenama. To mi je prirodnije jer se fondovi tako lakše uspoređuju.",
    "Hotellingov test ovdje ne odbacuje nul-hipotezu. Intervali pokazuju očekivan redoslijed širine: obični `t`, zatim Bonferroni, pa `T²`.",
    "Na korelacijskoj matrici se već vidi odvajanje dioničkih, obvezničkih i robnih ETF-ova.",
    "Ovdje se lijepo vidi da su `X1` i `X2` povezane u istom smjeru, a `X3` ide suprotno od `X1`. Kad sam dodao linearnu kombinaciju postojećih varijabli, determinant je pao na nulu, što je i očekivano jer nova varijabla ne donosi novu informaciju.",
    "Elipse prikazuju skupove točaka jednake Mahalanobisove udaljenosti. U simulacijama se vidi da se kod uzoračke sredine kovarijancija smanjuje za faktor `1/n`.",
    "Na grafovima se vidi pozitivna veza između `X1` i `X2`, dok je veza između `X1` i `X3` negativna. Kad uvedemo linearnu ovisnost ili ostavimo premalo informacija u uzorku, generalizirana varijanca pada na nulu.",
    "Na elipsama se vidi smjer i jačina kovarijance. Kod uzoračke sredine raspršenje je manje nego kod pojedinačnih opservacija, što se slaže s faktorom `1/n` u kovarijanciji.",
    "Prva komponenta mi ovdje izgleda kao opći tržišni faktor, a sljedeće više odvajaju pojedine skupine fondova.",
    "Prva komponenta najviše prati opći tržišni faktor, a sljedeće više razdvajaju pojedine klase imovine.",
    "Faktorska analiza daje sličnu sliku kao PCA. Veća specifična varijanca znači da fond manje ovisi o zajedničkim faktorima.",
    "Faktorska analiza daje sličnu sliku kao PCA. Veće specifične varijance znače da pojedini ETF manje ovisi o zajedničkim faktorima.",
    "Ručno i ugrađeno rješenje poklapaju se do numeričke pogreške. U većem modelu `SPY` je najlakše objasniti ostalim ETF-ovima.",
    "Prvi kanonički par nosi najviše zajedničke informacije. Iz strukturnih korelacija se najlakše vidi koji fondovi najviše sudjeluju u tom paru.",
    "Prvi kanonički par nosi najveći dio zajedničke informacije između dvaju skupova ETF-ova. Strukturne korelacije olakšavaju interpretaciju.",
    "Pripremljena su dva skupa varijabli za CCA.",
}

LEGACY_SUBSTRINGS = [
    "Bilješka uz rješenje",
    "Od ove točke nadalje svuda koristim",
    "Dalje koristim tjedne povrate",
    "Odavde nadalje radim s tjednim povratima",
    "Ovdje nisam odbacio nul-hipotezu",
    "Hotellingov test ovdje ne odbacuje",
    "Na grafovima se vidi pozitivna veza između `X1` i `X2`",
    "Na elipsama se vidi smjer i jačina kovarijance",
    "Ovdje se lijepo vidi da su `X1` i `X2` povezane",
    "Elipse prikazuju skupove točaka jednake Mahalanobisove udaljenosti",
    "Prva komponenta mi ovdje izgleda",
    "Pripremljena su dva skupa varijabli za CCA",
    "Ručno i ugrađeno rješenje poklapaju se do numeričke pogreške",
]


def main():
    notebook_path = Path("lab_1/MAP-2026-LAB1.ipynb")
    nb = nbf.read(notebook_path, as_version=4)

    inserted_markdowns = set(MARKDOWN_AFTER.values()) | LEGACY_MARKDOWNS
    original_code_positions = sorted(CODE_CELLS.keys())

    new_cells = []
    code_counter = 0

    for cell in nb.cells:
        if cell.cell_type == "markdown":
            if cell.source in inserted_markdowns:
                continue
            if any(fragment in cell.source for fragment in LEGACY_SUBSTRINGS):
                continue

        if cell.cell_type == "code":
            original_idx = original_code_positions[code_counter]
            cell.source = CODE_CELLS[original_idx]
            cell.outputs = []
            cell.execution_count = None
            new_cells.append(cell)
            if original_idx in MARKDOWN_AFTER:
                new_cells.append(nbf.v4.new_markdown_cell(MARKDOWN_AFTER[original_idx]))
            code_counter += 1
        else:
            new_cells.append(cell)

    nb.cells = new_cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.12",
        "mimetype": "text/x-python",
        "file_extension": ".py",
        "pygments_lexer": "ipython3",
        "codemirror_mode": {"name": "ipython", "version": 3},
        "nbconvert_exporter": "python",
    }

    nbf.write(nb, notebook_path)
    print(f"Ažuriran je notebook: {notebook_path}")


if __name__ == "__main__":
    main()
