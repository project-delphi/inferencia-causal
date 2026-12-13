# Take-home exercises: worked solutions (English deck, "Take-home" slides)
# ------------------------------------------------------------------------
# Base R only (>= 4.0). Run from the repository root:
#   Rscript code/take_home.R
#
# Exercise 1 uses data/lalonde.csv: the National Supported Work (NSW) job-training
#   experiment as prepared by Dehejia & Wahba (1999), 185 trainees and 260 randomized
#   controls, plus 2,490 non-experimental PSID households (see data/README.md).
# Exercise 2 uses data/nhefs.csv: the NHEFS smoking-cessation data used in Hernán & Robins,
#   "Causal Inference: What If", chapters 12-13 (1,629 smokers; 63 have no 1982 weight).
#   Columns copied from the CRAN package causaldata 0.1.4 (MIT licence), which redistributes
#   the book's NHEFS file; the survey itself is public (wwwn.cdc.gov/nchs/nhanes/nhefs/).
# Exercises 3-5 are design questions: their answer sketches are comments at the end.
#
# Every number quoted on the take-home slides is printed by this script.

dollars <- function(x) paste0(ifelse(x < 0, "-", ""), "$", formatC(abs(round(x)), format = "d", big.mark = ","))
show <- function(label, x) cat(sprintf("%-58s %s\n", label, x))

# ===========================================================================
# Exercise 1. LaLonde: can observational data recover an experiment?
# ===========================================================================
ll <- read.csv("data/lalonde.csv")
ll$u74 <- as.numeric(ll$re74 == 0)                  # no earnings in 1974
ll$u75 <- as.numeric(ll$re75 == 0)

cat("\n== Exercise 1: LaLonde (NSW trainees vs PSID households)\n")

# 1a. The experimental benchmark: trainees minus randomized controls ---------
ex <- subset(ll, sample != "psid")
bench <- lm(re78 ~ treat, data = ex)
show("Experimental benchmark (ATT = ATE, randomized):", paste0(dollars(coef(bench)[["treat"]]),
     "  (SE ", dollars(summary(bench)$coef["treat", "Std. Error"]), ")"))

# 1b. The observational sample: the same 185 trainees, 2,490 PSID controls --
ob <- subset(ll, sample != "nsw_control")
show("Naive difference, trainees - PSID:", dollars(mean(ob$re78[ob$treat == 1]) - mean(ob$re78[ob$treat == 0])))
show("Mean 1975 earnings, trainees / PSID:", paste(dollars(mean(ob$re75[ob$treat == 1])), "/", dollars(mean(ob$re75[ob$treat == 0]))))

# Adjustment sets. All variables are settled before training (none is post-treatment).
sets <- list(
  demographics = "age + educ + black + hisp + married + nodegree",
  plus_earnings = "age + educ + black + hisp + married + nodegree + re74 + re75",
  flexible = "age + I(age^2) + educ + I(educ^2) + black + hisp + married + nodegree + re74 + re75 + u74 + u75"
)

# Three ATT estimators. Regression: fit mu_0(x) on the controls, average Y - mu_0(x) over the
# trainees. IPW: control weights e/(1 - e), normalized (Hajek). AIPW: both, combined.
att <- function(d, rhs) {
  ps <- suppressWarnings(glm(as.formula(paste("treat ~", rhs)), family = binomial, data = d))
  e  <- fitted(ps)
  m0 <- predict(lm(as.formula(paste("re78 ~", rhs)), data = subset(d, treat == 0)), newdata = d)
  t  <- d$treat == 1
  o  <- e / (1 - e)
  c(regression = mean(d$re78[t] - m0[t]),
    ipw        = mean(d$re78[t]) - sum(o[!t] * d$re78[!t]) / sum(o[!t]),
    aipw       = (sum(d$re78[t] - m0[t]) - sum(o[!t] * (d$re78[!t] - m0[!t]))) / sum(t))
}

# 1c. Overlap: how many PSID households look like a trainee? --------------------
ps_e <- fitted(suppressWarnings(glm(as.formula(paste("treat ~", sets$plus_earnings)), family = binomial, data = ob)))
show("PSID households with e-hat < 0.01 (plus_earnings set):", paste(sum(ps_e[ob$treat == 0] < 0.01), "of", sum(ob$treat == 0)))
show("Trainees with e-hat < 0.01:", paste(sum(ps_e[ob$treat == 1] < 0.01), "of", sum(ob$treat == 1)))

# Common support: drop PSID households whose e-hat is below the smallest trainee's
# (Dehejia & Wahba's rule), then refit everything on what is left.
support <- function(d, rhs) {
  e <- fitted(suppressWarnings(glm(as.formula(paste("treat ~", rhs)), family = binomial, data = d)))
  d[d$treat == 1 | e >= min(e[d$treat == 1]), ]
}

# 1d. ATT, three ways, three sets, full sample and common support ---------------
cat("\nATT estimates (US dollars, 1978 earnings); experimental benchmark $1,794\n")
cat(sprintf("%-15s %-16s %11s %11s %11s %8s\n", "set", "sample", "regression", "IPW", "AIPW", "controls"))
for (nm in names(sets)) {
  for (cs in c(FALSE, TRUE)) {
    d <- if (cs) support(ob, sets[[nm]]) else ob
    a <- att(d, sets[[nm]])
    cat(sprintf("%-15s %-16s %11s %11s %11s %8d\n", nm, if (cs) "common support" else "all PSID",
                dollars(a[["regression"]]), dollars(a[["ipw"]]), dollars(a[["aipw"]]), sum(d$treat == 0)))
  }
}

# 1e. A bootstrap interval for one choice: AIPW, plus_earnings, common support ----
set.seed(2026)
cs_d <- support(ob, sets$plus_earnings)
bs <- replicate(500, {
  b <- ob[c(sample(which(ob$treat == 1), replace = TRUE), sample(which(ob$treat == 0), replace = TRUE)), ]
  att(support(b, sets$plus_earnings), sets$plus_earnings)[["aipw"]]
})
a_cs <- att(cs_d, sets$plus_earnings)[["aipw"]]
show("AIPW, plus_earnings, common support, 95% bootstrap CI:",
     paste0(dollars(a_cs), "  [", dollars(a_cs - 1.96 * sd(bs)), ", ", dollars(a_cs + 1.96 * sd(bs)), "]"))

# 1f. A placebo test you can run without an experiment ---------------------------
# Training started after 1975, so it cannot have changed 1975 earnings. Rerun the same
# analysis with re75 as the outcome, adjusting for 1974 history only. A good method should
# find about what the experiment finds for re75 (trainees minus randomized controls).
show("Experimental 'effect' on 1975 earnings (placebo benchmark):",
     dollars(mean(ex$re75[ex$treat == 1]) - mean(ex$re75[ex$treat == 0])))
pl <- "age + educ + black + hisp + married + nodegree + re74 + u74"
att_y <- function(d, rhs, y) { d$re78 <- d[[y]]; att(d, rhs) }   # att() reads re78
for (cs in c(FALSE, TRUE)) {
  d <- if (cs) support(ob, pl) else ob
  a <- att_y(d, pl, "re75")
  show(sprintf("Placebo ATT on re75, %s (reg / IPW / AIPW):", if (cs) "common support" else "all PSID"),
       paste(dollars(a[["regression"]]), "/", dollars(a[["ipw"]]), "/", dollars(a[["aipw"]])))
}

# ===========================================================================
# Exercise 2. NHEFS: does quitting smoking make you gain weight?
# ===========================================================================
cat("\n== Exercise 2: NHEFS (Hernán & Robins, What If, chapters 12-13)\n")
nh <- read.csv("data/nhefs.csv")
nu <- subset(nh, !is.na(wt82_71))                    # the 1,566 with a 1982 weight
show("Individuals / with 1982 weight / quitters among them:", paste(nrow(nh), "/", nrow(nu), "/", sum(nu$qsmk)))

# 2a. Crude difference ------------------------------------------------------
crude <- lm(wt82_71 ~ qsmk, data = nu)
ci <- confint(crude)["qsmk", ]
show("Mean weight gain, quitters / non-quitters (kg):", sprintf("%.1f / %.1f", mean(nu$wt82_71[nu$qsmk == 1]), mean(nu$wt82_71[nu$qsmk == 0])))
show("Crude difference (kg), 95% CI:", sprintf("%.1f  [%.1f, %.1f]", coef(crude)[["qsmk"]], ci[1], ci[2]))
# Why adjustment raises the estimate: quitters were older, and older people gained less
show("Mean age, quitters / non-quitters (years):", sprintf("%.1f / %.1f", mean(nu$age[nu$qsmk == 1]), mean(nu$age[nu$qsmk == 0])))
show("Correlation of age and weight change:", sprintf("%.2f", cor(nu$age, nu$wt82_71)))

# 2b. IP weighting (book Program 12.2): logistic model for quitting, 9 baseline confounders
L <- "sex + race + age + I(age^2) + as.factor(education) + smokeintensity + I(smokeintensity^2) +
      smokeyrs + I(smokeyrs^2) + as.factor(exercise) + as.factor(active) + wt71 + I(wt71^2)"
ps <- glm(as.formula(paste("qsmk ~", L)), family = binomial, data = nu)
e  <- fitted(ps)
w  <- ifelse(nu$qsmk == 1, 1 / e, 1 / (1 - e))
sw <- ifelse(nu$qsmk == 1, mean(nu$qsmk) / e, (1 - mean(nu$qsmk)) / (1 - e))
show("Nonstabilized weights: range, mean:", sprintf("%.2f to %.1f, mean %.2f", min(w), max(w), mean(w)))
show("Stabilized weights: range, mean:", sprintf("%.2f to %.2f, mean %.2f", min(sw), max(sw), mean(sw)))

# Weighted least squares of Y on qsmk, with a robust (sandwich, HC0) SE: valid but conservative
robust_ci <- function(fit, wt) {
  X <- model.matrix(fit); r <- resid(fit)
  B <- solve(crossprod(X, X * wt)); M <- crossprod(X, X * (wt * r)^2)
  se <- sqrt((B %*% M %*% B)[2, 2])
  coef(fit)[[2]] + c(0, -1, 1) * qnorm(0.975) * se
}
ipw <- robust_ci(lm(wt82_71 ~ qsmk, data = nu, weights = w), w)
show("IP weighted effect (kg), robust 95% CI:", sprintf("%.1f  [%.1f, %.1f]", ipw[1], ipw[2], ipw[3]))

# 2c. Standardization (book Programs 13.2-13.4): outcome model with qsmk x intensity,
# fitted on the 1,566 with a 1982 weight, averaged over all 1,629 participants
om_f <- as.formula(paste("wt82_71 ~ qsmk + qsmk:smokeintensity +", L))
std <- function(d) {
  om <- lm(om_f, data = d)                           # rows with missing wt82_71 are dropped in the fit
  c(mean(predict(om, transform(d, qsmk = 1))), mean(predict(om, transform(d, qsmk = 0))))
}
m <- std(nh)
set.seed(1)
bs <- replicate(1000, diff(rev(std(nh[sample(nrow(nh), replace = TRUE), ]))))
show("Standardized means, everyone quits / nobody quits (kg):", sprintf("%.2f / %.2f", m[1], m[2]))
show("Standardized effect (kg), 95% bootstrap CI (1,000):", sprintf("%.1f  [%.1f, %.1f]", m[1] - m[2],
     m[1] - m[2] - qnorm(0.975) * sd(bs), m[1] - m[2] + qnorm(0.975) * sd(bs)))

# 2d. Your call: the file also holds variables measured in 1982, after quitting ----
# None of them belongs in the adjustment set. Watch what the worst one does:
# 1982 weight is the outcome in disguise (wt82_71 = wt82 - wt71, and wt71 is already in L).
fit_with <- function(extra, d = nu) coef(lm(as.formula(paste("wt82_71 ~ qsmk +", L, extra)), data = d))[["qsmk"]]
show("Outcome regression on qsmk + the 9 confounders (kg):", sprintf("%.1f", fit_with("")))
show("... + 1982 weight wt82 (the outcome in disguise):", sprintf("%.1f", fit_with("+ wt82")))
show("... + smkintensity82_71 (caused by quitting):", sprintf("%.1f", fit_with("+ smkintensity82_71")))
show("Quitters: smkintensity82_71 + smokeintensity, max |.|:",
     sprintf("%.0f", max(abs(nu$smkintensity82_71[nu$qsmk == 1] + nu$smokeintensity[nu$qsmk == 1]))))
# smkintensity82_71 barely moves the answer here only because, for quitters, it is exactly minus
# the 1971 intensity already in L. That is luck, not a licence: the graph says leave it out.
# 1982 price of cigarettes in the state: a candidate instrument (What If, chapter 16), not a
# confounder. It predicts quitting only weakly, so adding it to the IPW model changes little:
nup <- subset(nu, !is.na(price82))
ipw_on <- function(rhs) {
  e <- fitted(glm(as.formula(paste("qsmk ~", rhs)), family = binomial, data = nup))
  wt <- ifelse(nup$qsmk == 1, 1 / e, 1 / (1 - e))
  robust_ci(lm(wt82_71 ~ qsmk, data = nup, weights = wt), wt)
}
i1 <- ipw_on(L); i2 <- ipw_on(paste(L, "+ price82"))
show(sprintf("IPW on the %d with a price, without / with price82:", nrow(nup)),
     sprintf("%.1f [%.1f, %.1f] / %.1f [%.1f, %.1f]", i1[1], i1[2], i1[3], i2[1], i2[2], i2[3]))

# ===========================================================================
# Exercises 3-5: design before data (answer sketches; no data needed)
# ===========================================================================
# 3. Target trial for the NHEFS question (Hernán & Robins 2016, AJE). Eligibility: current
#    smokers aged 25-74 at baseline. Strategies: quit now vs keep smoking. Assignment:
#    random. Time zero: assignment, at the baseline visit. Follow-up: about 10 years.
#    Outcome: weight change. Contrast: intention-to-treat or per-protocol mean difference.
#    The NHEFS analysis departs from it: treatment is "had quit by 1982", known only at the
#    end of follow-up, so eligibility, assignment and time zero are not aligned, and only
#    people who survived and answered in 1982 are included (What If, Fine Point 12.1).
# 4. (a) Bus pass at 65: regression discontinuity in age; worry that pensions and retirement
#    also change at 65 (a compound treatment). (b) Minimum wage in some provinces in 2025:
#    difference in differences; check pre-trends; with staggered adoption, avoid plain TWFE.
#    (c) Tutoring by lottery with imperfect take-up: the lottery is an instrument; the ITT is
#    the effect of winning; dividing it by the jump in attendance gives the LATE (compliers).
# 5. A five-sentence report: estimand and why; adjustment set and the paths it closes;
#    estimate and interval; sensitivity (how strong a hidden factor must be); one limitation.
