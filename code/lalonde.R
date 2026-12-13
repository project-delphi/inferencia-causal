# LaLonde (1986): can observational methods recover an experiment?
# ------------------------------------------------------------------
# Companion to the LaLonde slides of the English edition (Section 4).
# data/lalonde.csv: Dehejia & Wahba's (1999) subsample of the NSW men
# (185 enrollees, 260 randomized controls) and the 2,490 PSID-1 men.
# Earnings in 1982 dollars. Target: the ATT, E[Y(1) - Y(0) | T = 1].
# Base R only (>= 4.0), run from the repository root:
#   Rscript code/lalonde.R

d <- read.csv("data/lalonde.csv")
d$u74 <- as.numeric(d$re74 == 0)
d$u75 <- as.numeric(d$re75 == 0)
enr <- d$sample == "nsw_treated"
ctl <- d$sample == "nsw_control"
psid <- d$sample == "psid"
dollars <- function(x) format(round(x), big.mark = ",")

# 1. The experiment: enrollees vs randomized controls ------------------------
welch <- function(y1, y0) {
  est <- mean(y1) - mean(y0)
  se <- sqrt(var(y1) / length(y1) + var(y0) / length(y0))
  c(est = est, se = se, lo = est - 1.96 * se, hi = est + 1.96 * se)
}
bench <- welch(d$re78[enr], d$re78[ctl])            # +1,794 (SE 671), band 479 to 3,109
cat("Experimental benchmark:", dollars(bench["est"]), " SE", dollars(bench["se"]),
    " 95% band", dollars(bench["lo"]), "to", dollars(bench["hi"]), "\n")
cat("Raw gap, enrollees - PSID men:", dollars(mean(d$re78[enr]) - mean(d$re78[psid])), "\n")   # -15,205
cat("Mean earnings 1974 / 1975 / 1978:\n")
print(round(sapply(list(enrollees = enr, turned_away = ctl, PSID = psid),
                   function(m) colMeans(d[m, c("re74", "re75", "re78")]))))

# 2. The estimators of the ATT (enrollees vs PSID men) ------------------------
# Propensity score: logistic regression of T on X among enrollees + PSID men.
# Earnings enter in $1,000s; age also as (age - 25)^2 / 100, as in the studio.
design <- function(cov) {
  X <- matrix(1, nrow(d), 1)
  for (v in cov) {
    X <- cbind(X, if (v %in% c("re74", "re75")) d[[v]] / 1000 else d[[v]])
    if (v == "age") X <- cbind(X, (d$age - 25)^2 / 100)
  }
  X
}

att <- function(cov, rule = "none", out = "re78") {
  X <- design(cov)
  obs <- !ctl
  # glm warns that some fitted probabilities are numerically 0: many PSID men look nothing like an enrollee
  fit <- suppressWarnings(glm.fit(X[obs, ], as.numeric(enr[obs]), family = binomial(),
                                  control = glm.control(epsilon = 1e-14, maxit = 100)))
  eta <- drop(X %*% fit$coefficients)                 # log-odds of e-hat, for everyone
  e <- plogis(eta)
  outside <- psid & (eta < min(eta[enr]) | eta > max(eta[enr]))
  keep <- switch(rule, none = rep(TRUE, nrow(d)),
                 dw = !outside,                       # Dehejia-Wahba: drop PSID men outside the enrollees' range
                 crump = e >= 0.1 & e <= 0.9)         # Crump et al.: keep everyone with 0.1 <= e-hat <= 0.9
  t <- enr & keep; c0 <- psid & keep; k <- ctl & keep
  y <- d[[out]]
  # Regression (g-computation for the ATT): outcome model among the kept PSID men
  ols <- lm.fit(X[c0, , drop = FALSE], y[c0])
  b <- ols$coefficients; b[is.na(b)] <- 0               # a collinear column gets 0
  mu0 <- drop(X %*% b)
  reg <- mean(y[t] - mu0[t])
  # IPW with ATT weights e/(1 - e) = exp(log-odds), normalized (Hajek)
  w <- exp(eta[c0])
  ipw <- mean(y[t]) - sum(w * y[c0]) / sum(w)
  aipw <- reg - sum(w * (y[c0] - mu0[c0])) / sum(w)
  # 1-nearest-neighbour matching on the log-odds, with replacement; ties averaged
  ec <- eta[c0]; yc <- y[c0]
  twin <- sapply(eta[t], function(a) { dd <- abs(ec - a); mean(yc[dd <= min(dd) + 1e-9]) })
  match <- mean(y[t] - twin)
  bk <- welch(y[t], y[k])                             # the experiment's answer for the same enrollees
  c(diff = mean(y[t]) - mean(y[c0]), reg = reg, ipw = ipw, aipw = aipw, match = match,
    bench = unname(bk["est"]), lo = unname(bk["lo"]), hi = unname(bk["hi"]),
    ess = sum(w)^2 / sum(w^2), enrollees = sum(t), psid = sum(c0))
}

all10 <- c("age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75", "u74", "u75")
runs <- list(
  "Demographics only"            = att(all10[1:6]),
  "Earnings only"                = att(c("re74", "re75", "u74", "u75")),
  "Earnings only, DW rule"       = att(c("re74", "re75", "u74", "u75"), "dw"),
  "All ten"                      = att(all10),
  "All ten, DW rule"             = att(all10, "dw"),
  "All ten, Crump rule"          = att(all10, "crump"),
  "Placebo (1975), all eight"    = att(setdiff(all10, c("re75", "u75")), out = "re75")
)
cat("\nATT estimates (1982 dollars) against the experiment's 95% band for the same enrollees:\n")
tab <- do.call(rbind, runs)
print(round(tab[, c("reg", "ipw", "aipw", "match", "bench", "lo", "hi")]))
cat("\nEffective sample size of the ATT weights, and who is kept:\n")
print(round(tab[, c("ess", "enrollees", "psid")], 1))
# Expected (as on the slides and in the notes):
#   Demographics only   -5,125  -4,686  -4,525  -5,378
#   Earnings only          230   1,787   1,796   1,132   (DW rule: regression 859)
#   All ten                740   2,691   2,799   1,638   ESS 10
#   All ten, DW          2,369   2,247   2,638   1,609   ESS 17, 1,107 PSID men kept
#   All ten, Crump        -181  -1,037  -1,063    -263   95 enrollees; benchmark 1,125, band -679 to 2,930
#   Placebo, all eight  -2,568  -1,580  -1,974  -1,729   vs experimental 265, band -333 to 863

# 3. The classic one-coefficient regression (not the ATT) --------------------
o <- !ctl
ols <- lm(re78 ~ treat + age + I(age^2) + educ + black + hisp + married + nodegree +
            re74 + re75 + u74 + u75, data = d[o, ])
cat("\nOLS beta_T, enrollees + PSID men, all ten covariates:", dollars(coef(ols)[["treat"]]), "\n")   # 67
