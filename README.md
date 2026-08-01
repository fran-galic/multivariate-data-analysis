# Multivariate Data Analysis

Laboratory work for the **Multivariate Data Analysis** course at the University of Zagreb Faculty of Electrical Engineering and Computing (FER), completed during the 2025/2026 academic year.

The repository contains two solved laboratory assignments implemented in Python and presented as executed Jupyter notebooks. The emphasis is on connecting the mathematical foundations of multivariate statistics with interpretable analyses of financial and categorical data.

## Course overview

Multivariate data analysis extends univariate and bivariate statistical methods to datasets in which several dependent or independent variables must be considered simultaneously. The course covers the geometry and probability theory behind these methods, regression techniques for correlated and high-dimensional data, and methods based on eigenvalue and singular value decompositions.

The main learning objectives are to:

- understand the assumptions and mathematical foundations of common multivariate methods;
- select an appropriate method for a given analytical problem;
- apply multivariate regression, dimensionality reduction, classification and dependence analysis;
- interpret statistical output in the context of the original data;
- recognize the practical limitations of each method.

The syllabus includes statistical distance, random vectors and matrices, the multivariate normal distribution, inference on mean vectors, principal component and factor analysis, multivariate regression, canonical correlation, discriminant analysis, clustering and multidimensional scaling, correspondence analysis, survival analysis, time-series analysis and lasso regression.

## Laboratory assignments

| Assignment | Topics | Data |
| --- | --- | --- |
| [Laboratory 1](lab_1/Fran_Galic_0036546889.ipynb) | Sample geometry, multivariate normal distribution, statistical inference, PCA, factor analysis, multivariate regression and canonical correlation | Weekly prices of 18 exchange-traded funds |
| [Laboratory 2](lab_2/Fran_Galic_0036546889_lab_2.ipynb) | Linear discriminant analysis, multidimensional scaling, correspondence analysis and time-series analysis | Classical music catalogue and ETF prices |

### Laboratory 1

The first assignment develops the core methods of the course, starting with small numerical examples and continuing with a financial dataset.

- **Sample geometry:** sample means, covariance and correlation matrices, Mahalanobis distance, deviation vectors and generalized variance.
- **Multivariate normal distribution:** simulation, equal-density ellipses, covariance structure and the sampling distribution of the mean vector.
- **Statistical inference:** Hotelling's T-squared test, joint confidence regions and a comparison of simultaneous, univariate and Bonferroni-adjusted intervals.
- **ETF return analysis:** transformation of weekly prices into returns and exploration of their dependence structure.
- **Principal component analysis:** component selection, explained variance and interpretation of loadings as common market and asset-class effects.
- **Factor analysis:** principal-factor and maximum-likelihood estimates, specific variances and varimax rotation.
- **Multivariate linear regression:** a manual least-squares solution, comparison with `scikit-learn` and coefficient significance in a larger model.
- **Canonical correlation analysis:** dependence between two groups of ETFs through canonical scores, correlations and structural loadings.

### Laboratory 2

The second assignment applies later course topics to categorical data and financial time series.

- **Linear discriminant analysis:** classification and visual separation of composers by musical period using standardized composition-category profiles.
- **Multidimensional scaling:** comparison of musical periods using total variation distance and a custom dissimilarity measure, followed by metric and non-metric two-dimensional embeddings.
- **Correspondence analysis:** relationships between composers and composition categories, as well as countries and musical periods, interpreted through inertia and biplot geometry.
- **Time-series analysis:** weekly SPY log returns, autocorrelation diagnostics, stationarity considerations and selection of a parsimonious ARMA model using residual checks.

Both notebooks include the assignment statements, implementation, tabular and graphical output, and short interpretations of the main results.

## Repository structure

```text
.
├── lab_1/
│   ├── Fran_Galic_0036546889.ipynb
│   └── ETFprices.csv
├── lab_2/
│   ├── Fran_Galic_0036546889_lab_2.ipynb
│   ├── classical_data.csv
│   └── ETFprices.csv
├── scripts/
│   ├── build_lab1_notebook.py
│   └── build_lab2_notebook.py
├── main.py
├── pyproject.toml
└── uv.lock
```

The notebooks are the primary deliverables. The `scripts` directory contains the helper scripts used while assembling their code and explanatory cells. Each laboratory directory is self-contained and includes the data required by its notebook.

## Running the notebooks

The project targets Python 3.12 and uses [uv](https://docs.astral.sh/uv/) for dependency and environment management.

```bash
git clone https://github.com/fran-galic/multivariate-data-analysis.git
cd multivariate-data-analysis
uv sync
uv run jupyter lab
```

Open the notebooks from the repository root so that their relative dataset paths resolve correctly. The committed notebooks already contain executed outputs, which means they can also be reviewed directly on GitHub without running the environment locally.

The main libraries used are NumPy, pandas, SciPy, Matplotlib, seaborn, scikit-learn, statsmodels and factor-analyzer. Exact versions are recorded in `uv.lock`.

## Course information

| Item | Details |
| --- | --- |
| Institution | University of Zagreb, Faculty of Electrical Engineering and Computing |
| Academic year | 2025/2026 |
| Semester | Summer |
| Credits | 5 ECTS |
| Teaching format | 45 hours of lectures, 15 hours of exercise classes and 15 hours of laboratory work |

- **Course coordinators:** Zvonko Kostanjčar, Damir Pintar and Stjepan Begušić
- **Lecturers:** Bojana Dalbelo Bašić and Azra Tafro
- **Exercise instructors:** Jana Faber, Jana Juroš and Lovre Mrčela
- **Laboratory instructors:** Lovre Mrčela, Jana Faber and Jana Juroš

The official course page is available on the [FER website](https://www.fer.unizg.hr/predmet/map_a).

## Note

This is a personal repository of completed coursework, not an official FER course repository. Students currently taking the course should follow the applicable rules on independent work and submission.
