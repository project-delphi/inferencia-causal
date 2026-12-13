# Data

Small real datasets that the English deck, the companion scripts in `code/` and the checks in `verify/` load.
Each file is listed with where it comes from. If you add a file, add it here. The deck's slide "The data in this deck"
introduces these two datasets alongside the kidney stones (Charig et al. 1986) and Berkeley admissions (R's
`UCBAdmissions`), which are small enough to type into the slides.

## `lalonde.csv`: the National Supported Work job-training study

This is the LaLonde (1986) data as prepared by Dehejia and Wahba (1999), with the PSID-1 comparison group. The file has
2,935 rows, one per man.

| `sample` | Rows | What it is |
|:--|--:|:--|
| `nsw_treated` | 185 | NSW participants randomly assigned to job training |
| `nsw_control` | 260 | NSW participants randomly assigned to the control group |
| `psid` | 2,490 | non-experimental comparison group from the Panel Study of Income Dynamics |

**Columns:**

| Column | Meaning |
|:--|:--|
| `treat` | 1 = job training |
| `age`, `educ` | age and years of education |
| `black`, `hisp`, `married`, `nodegree` | 0/1 indicators |
| `re74`, `re75`, `re78` | real earnings in 1974, 1975 and 1978, in 1982 dollars |

**Source.** Built from the `lalonde.exp` and `lalonde.psid` data sets of the R package
[qte](https://CRAN.R-project.org/package=qte) 2.1.0. The 185 treated rows are identical in both data sets and appear
here once.

**Checks.**

- Experimental difference in 1978 earnings: $1,794.
- Naive treated-vs-PSID difference: −$15,205.

`verify/16_lalonde.py` recomputes both.

**References.**

- LaLonde, R. J. (1986). Evaluating the econometric evaluations of training programs with experimental data.
  *American Economic Review* 76(4), 604–620.
- Dehejia, R. H. & Wahba, S. (1999). Causal effects in nonexperimental studies: reevaluating the evaluation of training
  programs. *Journal of the American Statistical Association* 94(448), 1053–1062.

## `nhefs.csv`: the NHEFS smoking-cessation data (Hernán & Robins, *What If*)

The NHANES I Epidemiologic Follow-up Study (NHEFS) subset that Hernán and Robins use in *Causal Inference: What If*,
chapters 12–17: 1,629 cigarette smokers aged 25–74 who had a baseline visit in 1971–75 and a follow-up visit in 1982.
One row per person. The take-home exercises and `code/take_home.R` use it.

| Rows | What it is |
|:--|:--|
| 1,629 | everyone (the book's standardization in §13.3 averages over these) |
| 1,566 | the rows with a 1982 weight (`wt82_71` not missing): the book's IP weighting in chapter 12 |

**Columns** (17 of the 67 in causaldata's `nhefs`; codes as in the book's codebook):

| Column | Meaning |
|:--|:--|
| `seqn` | person id |
| `qsmk` | 1 = quit smoking between baseline and 1982 (the treatment) |
| `wt82_71` | weight change 1971–1982, kg (the outcome); missing for 63 people |
| `sex` | 0 = male, 1 = female |
| `race` | 0 = white, 1 = black or other |
| `age` | age at baseline, years |
| `education` | 1 = 8th grade or less, 2 = high school dropout, 3 = high school, 4 = college dropout, 5 = college or more |
| `smokeintensity`, `smokeyrs` | cigarettes per day and years of smoking, at baseline |
| `exercise` | 0 = much exercise, 1 = moderate, 2 = little or none |
| `active` | 0 = very active, 1 = moderately active, 2 = inactive |
| `wt71` | weight at baseline, kg |
| `wt82` | weight in 1982, kg (`wt82_71` = `wt82` − `wt71`; measured after treatment) |
| `sbp`, `dbp` | systolic and diastolic blood pressure in 1982, mm Hg (after treatment; 77 and 81 missing) |
| `smkintensity82_71` | change in cigarettes per day, 1971–1982 (after treatment) |
| `price82` | average tobacco price in the state of residence in 1982, in 2008 US$ (92 missing) |

**Source.** Exported from the `nhefs` data set of the R package
[causaldata](https://CRAN.R-project.org/package=causaldata) 0.1.4 (MIT licence, © Nick Huntington-Klein), which
redistributes the book's NHEFS file; factors were written as the book's numeric codes and missing values as empty
cells. The survey itself is public: <https://wwwn.cdc.gov/nchs/nhanes/nhefs/>. The book and its data are at
<https://miguelhernan.org/whatifbook>.

**Checks** (against *What If*, version of 19 Aug 2026; `verify/17_capstone.py` recomputes each):

- Crude difference 2.5 kg (95 % CI 1.7, 3.4), §12.1.
- IP weighting 3.4 kg (95 % CI 2.4, 4.5); weights 1.05 to 16.7, mean 2.00; stabilized 0.33 to 4.30, §12.2–12.3.
- Standardization 5.18 − 1.66 = 3.5 kg, §13.3.

**Reference.**

- Hernán, M. A. & Robins, J. M. (2020). *Causal Inference: What If*. Boca Raton: Chapman & Hall/CRC.
