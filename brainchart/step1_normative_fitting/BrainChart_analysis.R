# Source this file to access the original fitting and calibration functions.
# Rscript BrainChart_analysis.R --help lists the standalone workflows.
script = tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
if (is.null(script)) {
  script = sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))[1]
}
folder = if (length(script) && !is.na(script)) dirname(normalizePath(script)) else getwd()
# Normative trajectories

probabilities = seq(0.005, 0.995, by = 0.005)
centile_columns = sprintf("Centile_%03d", round(probabilities * 1000))
volume_regions = c("GMV", "WMV", "Ventricles", "CBM", "BS", "Subcortical",
                   "HippocampusTransformed", "AmygdalaTransformed", "CaudateTransformed",
                   "PutamenTransformed", "PallidumTransformed", "Accumbens.areaTransformed",
                   "Thalamus.ProperTransformed", "VentralDCTransformed")
dti_regions = c(fa_mean = "FA (Mean)", fa_median = "FA (Median)",
                md_mean = "MD (Mean)", md_median = "MD (Median)")
model_orders = list(BS = c(1, 3), Subcortical = c(3, 3),
                    Accumbens.areaTransformed = c(3, 1), Thalamus.ProperTransformed = c(3, 1),
                    VentralDCTransformed = c(2, 3))

reference_curve = function(fit, model_data, dti = FALSE) {
  max_days = 365 * 90 + if (dti) 259 else 280
  age = seq(log(147), log(max_days), length.out = 300)
  grid = data.frame(LogAge = rep(age, 2), Sex = factor(rep(c("F", "M"), each = 300)))
  if (dti) grid$Site = factor("baseline", levels = levels(model_data$Site))
  keep = grid$LogAge >= min(model_data$LogAge) & grid$LogAge <= max(model_data$LogAge)
  pars = predictAll(fit, data = model_data, newdata = grid[keep, ], type = "response")
  ref = data.frame(LogAge = grid$LogAge, Sex = rep(c("Female", "Male"), each = 300),
                   PostConceptionDays = exp(grid$LogAge))
  Q = matrix(NA_real_, nrow(grid), length(probabilities), dimnames = list(NULL, centile_columns))
  Q[keep, ] = sapply(probabilities, function(p) {
    if (dti) qLOGNO(p, mu = pars$mu, sigma = pars$sigma) else
      qGG(p, mu = pars$mu, sigma = pars$sigma, nu = pars$nu)
  })
  data.frame(ref, Q)
}

fit_volume = function(data, region) {
  orders = model_orders[[region]]
  model_data = data.frame(Volume = data[[region]], LogAge = data$LogAge,
                          Sex = factor(substr(data$Sex, 1, 1), levels = c("F", "M")))
  model_data = model_data[is.finite(model_data$Volume) & model_data$Volume > 0, ]
  mu_formula = as.formula(sprintf("Volume ~ Sex + fp(LogAge, npoly = %d)", orders[1]))
  sigma_formula = as.formula(sprintf("~ Sex + fp(LogAge, npoly = %d)", orders[2]))
  fit = gamlss(mu_formula, sigma.formula = sigma_formula, nu.formula = ~1, family = GG,
               data = model_data, control = gamlss.control(n.cyc = 100, trace = FALSE))
  if (!isTRUE(fit$converged)) stop("Structural model did not converge for ", region)
  reference_curve(fit, model_data)
}

calibration_breaks = function(log_age, dti = FALSE) {
  x = log_age[is.finite(log_age)]
  merge_bins = function(b, narrow = FALSE) {
    repeat {
      count = if (narrow) diff(b) else tabulate(cut(x, b, include.lowest = TRUE, labels = FALSE),
                                                nbins = length(b) - 1)
      i = which(count < if (narrow) 0.01 else 10)[1]
      if (is.na(i) || length(count) <= 1) break
      if (i == 1 || (i < length(count) && count[i - 1] > count[i + 1])) i = i + 1
      b = b[-i]
    }
    b
  }
  breaks = seq(4.98, 10.41, by = 0.1)
  for (iter in 1:10) {
    last = breaks
    b = merge_bins(breaks)
    bins = cut(x, b, include.lowest = TRUE, labels = FALSE)
    breaks = b
    for (i in which(tabulate(bins, nbins = length(b) - 1) > 150)) {
      ages = x[which(bins == i)]
      for (k in round(length(ages) / 30):2) {
        q = as.numeric(quantile(ages, seq(0, 1, length.out = k + 1), type = 1))
        if (anyDuplicated(q)) next
        n = tabulate(cut(ages, q, include.lowest = TRUE, labels = FALSE), nbins = k)
        if (all(n >= 10)) {
          breaks = c(breaks, q[if (dti) 2:k else 1:k])
          break
        }
      }
    }
    breaks = merge_bins(sort(unique(breaks)))
    if (identical(last, breaks)) break
  }
  merge_bins(breaks, narrow = TRUE)
}

calibrate_region = function(ref, data, breaks) {
  centers = (head(breaks, -1) + tail(breaks, -1)) / 2
  for (sex in c("Female", "Male")) {
    rows = which(ref$Sex == sex)
    x = ref$LogAge[rows]
    d = data[data$Sex == sex, ]
    obs_bin = cut(d$LogAge, breaks, include.lowest = TRUE)
    ref_bin = cut(x, breaks, include.lowest = TRUE)
    bin_median = function(q) {
      vapply(split(q[rows], ref_bin), median, numeric(1), na.rm = TRUE)
    }
    obs = split(d$Volume, obs_bin)
    shift = vapply(obs, median, numeric(1), na.rm = TRUE) - bin_median(ref$Centile_500)
    ref_iqr = bin_median(ref$Centile_750) - bin_median(ref$Centile_250)
    obs_iqr = vapply(obs, IQR, numeric(1), na.rm = TRUE)
    scale = obs_iqr / ref_iqr
    scale[which(obs_iqr <= 0 | ref_iqr <= 0)] = NA_real_
    smooth_calibration = function(y, w, outside) {
      ok = is.finite(y)
      if (sum(ok) < 4) stop("Too few informative age bins for ", sex, ". Check coverage and within-bin variation.")
      mod = smooth.spline(centers[ok], y[ok], w = w[ok], df = 7)
      fit = predict(mod, x)$y
      fit[x < min(breaks) | x > max(breaks)] = outside
      fit
    }
    shift = smooth_calibration(shift, ifelse(centers <= log(280), 50, 1), 0)
    scale = smooth_calibration(scale, rep(1, length(centers)), 1)
    med = ref$Centile_500[rows]
    ref[rows, centile_columns] = med + shift + scale * (as.matrix(ref[rows, centile_columns]) - med)
  }
  ref
}

fit_dti = function(data, region) {
  FA = startsWith(region, "fa")
  Site = if (FA) data$FA_Site else data$MD_Site
  healthy = if (FA) data$FA_Reference else data$MD_Reference
  model_data = data.frame(Volume = data[[region]], LogAge = data$LogAge,
                          Sex = factor(substr(data$Sex, 1, 1), levels = c("F", "M")), Site = Site)
  all_data = model_data
  model_data = droplevels(model_data[healthy, ])
  mu_formula = if (nlevels(model_data$Site) > 1L) Volume ~ Sex + Site + pb(LogAge, df = 20) else Volume ~ Sex + pb(LogAge, df = 20)
  fit = gamlss(mu_formula,
               sigma.formula = ~ Sex + pb(LogAge, df = 3),
               family = LOGNO, data = model_data, control = gamlss.control(n.cyc = 100, trace = FALSE))
  if (!isTRUE(fit$converged)) stop("Diffusion model did not converge for ", region)
  curve = reference_curve(fit, model_data, dti = TRUE)
  observed = all_data$Volume
  ii = which(!is.na(Site) & Site != "baseline")
  if (!length(ii)) return(list(reference = curve, observed = observed, healthy = healthy))
  sites = all_data[ii, ]
  sites$Site = factor(sites$Site, levels = levels(model_data$Site))
  mu_site = predict(fit, what = "mu", type = "response", data = model_data, newdata = sites)
  sites$Site = factor("baseline", levels = levels(model_data$Site))
  mu_reference = predict(fit, what = "mu", type = "response", data = model_data, newdata = sites)
  observed[ii] = observed[ii] - exp(mu_site) + exp(mu_reference)
  list(reference = curve, observed = observed, healthy = healthy)
}

smooth_dti = function(curve) {
  for (sex in c("Female", "Male")) {
    i = which(curve$Sex == sex & curve$LogAge > log(360) & is.finite(curve$Centile_500))
    x = curve$LogAge[i]
    w = pmax(0, pmin(1, (x - (log(390) - 0.05)) / 0.1))
    w = w^2 * (3 - 2*w)
    smooth = function(y) {
      s = smooth.spline(x, y, df = 12)
      (1 - w) * y + w * predict(s, x)$y
    }
    med = curve$Centile_500[i]
    Q = as.matrix(curve[i, centile_columns])
    fit = smooth(med) + apply(Q - med, 2, smooth)
    curve[i, centile_columns] = t(apply(fit, 1, cummax))
  }
  curve
}

estimate_centile = function(data, region, value, curve) {
  scores = lapply(c("Female", "Male", "Average"), function(sex) {
    rows = which(data$Sex == sex & is.finite(value) & value != 0)
    if (!length(rows)) return(NULL)
    observed = value[rows]
    age = data$LogAge[rows]
    at_age = function(label) {
      g = curve[curve$Sex == label, ]
      Q = vapply(g[centile_columns], function(y) {
        approx(g$LogAge, y, xout = age, rule = 2)$y
      }, numeric(length(rows)))
      matrix(Q, nrow = length(rows))
    }
    if (sex == "Average") {
      Q = (at_age("Female") + at_age("Male")) / 2
    } else {
      Q = at_age(sex)
    }
    p = seq(5, 995, by = 5) / 1000
    k = rowSums(Q <= observed)
    score = p[pmax(1, k)]
    i = which(k > 0 & k < ncol(Q))
    lower = Q[cbind(i, k[i])]
    upper = Q[cbind(i, k[i] + 1)]
    score[i] = p[k[i]] + (p[k[i] + 1] - p[k[i]]) * ((observed[i] - lower) / (upper - lower))
    irregular = which(rowSums(Q[, -1] <= Q[, -ncol(Q)]) > 0)
    for (j in irregular) {
      sorted = order(Q[j, ])
      keep = sorted[!duplicated(Q[j, sorted])]
      score[j] = approx(Q[j, keep], p[keep], xout = observed[j], rule = 2)$y
    }
    out = data[rows, c("Disease", "Sex", "Subject", "AnalysisID", "CrossModalID", "ScanID", "LogAge")]
    out$Region = region
    out$Centile = score
    out
  })
  do.call(rbind, scores)
}

figure_data = function(measurement, ref, upper) {
  cols = c("Centile_005", "Centile_500", "Centile_995")
  grid = data.frame(Measurement = measurement, Sex = ref$Sex, PostConceptionDays = ref$PostConceptionDays,
                    LogAge = ref$LogAge, ref[cols])
  grid[is.finite(grid$Centile_500) & grid$LogAge >= log(147) & grid$LogAge <= upper, ]
}


# The clinical analysis is optional. No study records are loaded when sourcing.
if (sys.nframe() == 0L) {
  args = commandArgs(trailingOnly = TRUE)
  if (!length(args) || args[1] == "--help") {
    cat("Usage: Rscript BrainChart_analysis.R MODE OUTPUT INPUT [INPUT ...]\n",
        "calibrate  new-reference.rds  healthy.csv [healthy2.csv ...]\n",
        "fit        new-reference.rds  healthy.csv [healthy2.csv ...]\n",
        "study      results-directory  authorized-workspace.RData\n")
    quit(status = 0)
  }
  if (length(args) < 3 || !args[1] %in% c("fit","calibrate","study"))
    stop("Specify mode, output and input. See --help.")
  if (args[1] != "calibrate") suppressPackageStartupMessages({
    library(gamlss)
    library(gamlss.dist)
    library(splines)
    library(parallel)
  })
  if (args[1] != "study") {
    source(file.path(folder, "local_reference.R"))
    build_reference(args[1], args[2], args[-(1:2)], file.path(folder, "..", "normative_reference"))
  } else {
    if (length(args) != 3L) stop("Study mode requires exactly one authorized workspace")
    workspace = new.env(parent = emptyenv())
    contents = load(args[3], envir = workspace)
    if (!all(c("volume_data","diffusion_data","external_reference") %in% contents))
      stop("Expected volume_data, diffusion_data and external_reference")
    volume_data = workspace$volume_data
    diffusion_data = workspace$diffusion_data
    external_reference = workspace$external_reference
    out_dir = args[2]
    if (!dir.create(out_dir, recursive = TRUE, showWarnings = FALSE))
      stop("Choose a new output directory")

# Fig. 3a
message("Generating results for Fig. 3a | Macrostructural trajectories")

healthy_volume = volume_data[volume_data$Reference, ]
volume_breaks = calibration_breaks(healthy_volume$LogAge)
volume_curves = list()
volume_centiles = list()
for (region in volume_regions) {
  if (region %in% names(external_reference)) {
    ref = external_reference[[region]]
  } else {
    ref = fit_volume(healthy_volume, region)
  }
  data = healthy_volume[c("LogAge", "Sex")]
  data$Volume = healthy_volume[[region]]
  data = data[is.finite(data$Volume), ]
  observed = data[data$Volume != 0, ]
  curve = calibrate_region(ref, observed, volume_breaks)
  volume_curves[[region]] = curve
  if (region %in% c(names(external_reference), "BS") && any(data$Volume == 0)) {
    volume_curves[[region]] = calibrate_region(ref, data, volume_breaks)
  }
  if (region == "VentralDCTransformed") {
    sample_data = volume_data[volume_data$VentralDC_Sample, ]
    pwmi = sample_data[sample_data$Disease == "PWMI", ]
    sample_data = rbind(sample_data[sample_data$Disease != "PWMI", ],
                        transform(pwmi, Sex = "Female"), transform(pwmi, Sex = "Male"))
  } else {
    sample_data = volume_data[volume_data$Sample, ]
  }
  volume_centiles[[region]] = estimate_centile(sample_data, region, sample_data[[region]], curve)
}
volume_centiles = do.call(rbind, volume_centiles)

Fig3a = do.call(rbind, lapply(c("GMV", "WMV", "Ventricles", "Subcortical"), function(region) {
  figure_data(region, volume_curves[[region]], max(volume_breaks))
}))
write.csv(Fig3a, file.path(out_dir, "Fig3a.csv"), row.names = FALSE, na = "")


# Fig. 3b
message("Generating results for Fig. 3b | Microstructural trajectories")

dti_curves = list()
dti_breaks = list()
diffusion_centiles = list()
Fig3b = list()
for (region in names(dti_regions)) {
  model = fit_dti(diffusion_data, region)
  rows = model$healthy
  healthy = diffusion_data[rows, ]
  observed = healthy[c("LogAge", "Sex")]
  observed$Volume = model$observed[rows]
  breaks = calibration_breaks(observed$LogAge)
  curve = calibrate_region(model$reference, observed, breaks)
  label = dti_regions[[region]]
  diffusion_centiles[[region]] = estimate_centile(diffusion_data, label, model$observed, curve)
  dti_breaks[[region]] = calibration_breaks(observed$LogAge, dti = TRUE)
  dti_curves[[region]] = calibrate_region(smooth_dti(model$reference), observed, dti_breaks[[region]])
  if (region %in% c("fa_mean", "md_mean")) {
    Fig3b[[region]] = figure_data(label, dti_curves[[region]], max(dti_breaks[[region]]))
  }
}
diffusion_centiles = do.call(rbind, diffusion_centiles)
Fig3b = do.call(rbind, Fig3b)
write.csv(Fig3b, file.path(out_dir, "Fig3b.csv"), row.names = FALSE, na = "")


# Fig. 3c
message("Generating results for Fig. 3c | Lifespan milestones")

birth_days = 37 * 7
sex_order = c("Pooled", "Female", "Male")

common_grid = function(curves) {
  support = sapply(curves, function(x) {
    age = x$LogAge[is.finite(x$Centile_500)]
    range(age)
  })
  seq(max(support[1, ]), min(support[2, ]), length.out = 4096)
}

milestone_curve = function(ref, grid, upper) {
  curves = lapply(c("Female", "Male"), function(sex) {
    i = which(ref$Sex == sex & is.finite(ref$Centile_500) & ref$LogAge <= upper)
    x = ref$LogAge[i]
    y = ref$Centile_500[i]
    k = which(x > log(300))
    w = pmin(1, pmax(0, (x[k] - log(390) + 0.2) / 0.4))
    w = w^2 * (3 - 2*w)
    fit = smooth.spline(x[k], y[k], df = 5)
    y[k] = (1 - w) * y[k] + w * predict(fit, x[k])$y
    f = splinefun(x, y, method = "natural")
    z = cbind(f(grid), f(grid, deriv = 1))
    z[grid < min(x) | grid > max(x), ] = NA_real_
    z
  })
  list(Pooled = (curves[[1]] + curves[[2]]) / 2, Female = curves[[1]], Male = curves[[2]])
}

milestone_days = function(ref, grid, upper, region) {
  days = exp(grid)
  years = (days - birth_days) / 365
  curves = milestone_curve(ref, grid, upper)
  t(sapply(curves, function(z) {
    value = z[, 1]
    slope = z[, 2]
    peak = function(x, window) {
      ii = which(window & is.finite(x))
      days[ii[which.max(x[ii])]]
    }
    if (startsWith(region, "fa")) {
      c(Velocity = peak(abs(slope), years <= 40),
        Maximum = peak(value, years >= 5 & years <= 60), Minimum = peak(-value, years <= 0))
    } else if (startsWith(region, "md")) {
      c(Velocity = peak(abs(slope), years <= 40),
        Maximum = peak(value, years <= 0), Minimum = peak(-value, years >= 5 & years <= 60))
    } else {
      c(Velocity = peak(slope, years <= 40), Maximum = peak(value, years >= 0 & years <= 40))
    }
  }))
}

age_label = function(days) {
  years = (days - birth_days) / 365
  ifelse(days < birth_days, paste0(round(days / 7, 2), "GA"),
         ifelse(years < 1, paste0(round(12 * years, 2), "mo"), as.character(round(years, 4))))
}

main_milestones = function(curves, grid, upper) {
  measures = c(GMV = "Gray Matter", Subcortical = "Subcortical", WMV = "White Matter",
               fa_mean = "Mean FA", md_mean = "Mean MD", Accumbens.areaTransformed = "Accumbens",
               AmygdalaTransformed = "Amygdala", CaudateTransformed = "Caudate",
               HippocampusTransformed = "Hippocampus", PallidumTransformed = "Pallidum",
               PutamenTransformed = "Putamen", Thalamus.ProperTransformed = "Thalamus",
               VentralDCTransformed = "Ventral DC")
  rows = lapply(names(measures), function(region) {
    x = milestone_days(curves[[region]], grid, upper, region)
    labels = if (ncol(x) == 3) c("Max absolute velocity", "Peak maximum", "Peak minimum") else
      c("Max growth velocity", "Peak maximum")
    data.frame(Sex = sex_order, Milestone = rep(labels, each = 3), Measurement = measures[[region]],
               Age = age_label(as.vector(x)))
  })
  tab = do.call(rbind, rows)
  j = match(tab$Measurement, measures)
  group = ifelse(j <= 3, 1, ifelse(j <= 5, 2, 3))
  keep = group < 3 | (tab$Sex == "Pooled" & tab$Milestone == "Peak maximum")
  i = order(group, match(tab$Sex, sex_order), tab$Milestone, j)
  tab[i[keep[i]], ]
}

curves = c(volume_curves, dti_curves)
landmark_regions = c("WMV", "fa_mean", "md_mean")
grid = common_grid(curves[landmark_regions])
Fig3c = main_milestones(curves, grid, max(volume_breaks))
write.csv(Fig3c, file.path(out_dir, "Fig3c.csv"), row.names = FALSE)


# Common age axis
message("Performing common-age-axis analysis")

fit_LOGNO = function(data) {
  age = data$LogAge
  y = log(data$Volume)
  X = model.matrix(~ Sex + Site + LogAge, data)
  Z = model.matrix(~ Sex + LogAge, data)
  low = min(age) - diff(range(age)) * 0.01
  high = max(age) + diff(range(age)) * 0.01
  dx = (high - low) / 20
  knots = seq(low - 3 * dx, high + 3 * dx, by = dx)
  x = sort(unique(age))
  P = outer(x, knots, function(x, k) (x - k)^3 * (x > k))
  D = diff(diag(length(knots)), differences = 4) / (6 * dx^3)
  B = (P %*% t(D))[match(age, x), ]
  penalty = crossprod(diff(diag(ncol(B)), differences = 2))

  smoother = function(X, weights, df) {
    R = qr.R(qr(sqrt(weights) * B, tol = .Machine$double.eps^0.8))
    inverse = solve(R)
    eigenvalues = eigen(t(inverse) %*% penalty %*% inverse, symmetric = TRUE, only.values = TRUE)$values
    objective = function(a) sum(1 / (1 + exp(a) * eigenvalues)) - (df + 2)
    lambda = exp(if (sign(objective(-30)) == sign(objective(30))) 30 else uniroot(objective, c(-30, 30))$root)
    XX = chol2inv(chol(crossprod(X, weights * X)))
    BB = crossprod(B, weights * B)
    S = chol2inv(chol(BB + lambda * penalty))
    XB = crossprod(X, weights * B)
    criterion = 1e-6 * sum(weights)
    function(y, beta) {
      xy = crossprod(X, weights * y)
      by = crossprod(B, weights * y)
      for (k in 1:30) {
        alpha = XX %*% (xy - XB %*% beta)
        b = S %*% (by - crossprod(XB, alpha))
        change = b - beta
        beta = b
        if (sum(change * (BB %*% change)) <= criterion * sum(b * (BB %*% b))) break
      }
      list(lp = drop(X %*% alpha + B %*% beta), coef = beta)
    }
  }

  deviance = function(mu, s) sum(2 * s + (y - mu)^2 * exp(-2 * s))
  mu = (y + mean(y)) / 2
  s = rep(log(sd(y)), length(y))
  beta_mu = beta_sigma = numeric(ncol(B))
  sigma_fit = smoother(Z, rep(2, length(y)), 3)
  for (i in 1:100) {
    old = deviance(mu, s)
    weights = pmax(1e-10, pmin(1e10, exp(-2 * s)))
    mu_fit = smoother(X, weights, 20)
    for (j in 1:50) {
      before = deviance(mu, s)
      fit_mu = mu_fit(y, beta_mu)
      candidate = fit_mu$lp
      b = fit_mu$coef
      if (j > 1 && deviance(candidate, s) > before) {
        for (k in 1:5) {
          candidate = (mu + candidate) / 2
          b = (b + beta_mu) / 2
          if (before - deviance(candidate, s) > 0.001) break
        }
      }
      mu = candidate
      beta_mu = b
      if (abs(before - deviance(mu, s)) <= 0.001) break
    }
    beta_mu = fit_mu$coef
    for (j in 1:50) {
      before = deviance(mu, s)
      z = s + 0.5 * ((y - mu)^2 * exp(-2 * s) - 1)
      fit_sigma = sigma_fit(z, beta_sigma)
      candidate = fit_sigma$lp
      b = fit_sigma$coef
      if (j > 1 && deviance(mu, candidate) > before) {
        for (k in 1:5) {
          candidate = (s + candidate) / 2
          b = (b + beta_sigma) / 2
          if (before - deviance(mu, candidate) > 0.001) break
        }
      }
      s = candidate
      beta_sigma = b
      if (abs(before - deviance(mu, s)) <= 0.001) break
    }
    beta_sigma = fit_sigma$coef
    if (abs(old - deviance(mu, s)) <= 0.001) break
  }
  list(mu = mu, sigma = s, X = X, Z = Z, mu_smooth = drop(B %*% beta_mu),
       sigma_smooth = drop(B %*% beta_sigma), weights = weights)
}

diffusion_median = function(data) {
  fit = fit_LOGNO(data)
  x = data$LogAge
  grid = seq(log(147), log(birth_days + 365 * 90), length.out = 300)
  age = grid[grid >= min(x) & grid <= max(x)]
  male = data$Sex == "M"
  mu = lm.wfit(fit$X, fit$mu - fit$mu_smooth, fit$weights)$coefficients
  sigma = lm.wfit(fit$Z, fit$sigma - fit$sigma_smooth, rep(2, length(x)))$coefficients
  site = c(0, mu[3:(length(mu) - 1)])
  baseline = site[match("baseline", levels(data$Site))]
  f = suppressWarnings(splinefun(x, fit$mu_smooth, method = "natural"))
  g = suppressWarnings(splinefun(x, fit$sigma_smooth, method = "natural"))
  obs = mu[1] + mu[2] * male + mu[length(mu)] * x + f(x)
  adjusted = data$Volume - exp(obs + site[data$Site]) + exp(obs + baseline)
  loc = mu[1] + baseline + mu[length(mu)] * age + f(age)
  scale = sigma[1] + sigma[3] * age + g(age)
  value = c(loc, loc + mu[2])
  sd = exp(c(scale, scale + sigma[2]))
  q = exp(value + tcrossprod(sd, qnorm(seq_len(100) / 200)))
  k = which(age > log(360))
  t = age[k]
  spline = smooth.spline(t, t, df = 12, keep.stuff = TRUE)
  basis = splines::splineDesign(spline$fit$knot, (t - min(t)) / diff(range(t)))
  n = ncol(basis)
  band = matrix(spline$auxM$Sigma, nrow = n)
  penalty = matrix(0, n, n)
  for (j in 0:3) {
    i = seq_len(n - j)
    penalty[cbind(i, i+j)] = penalty[cbind(i+j, i)] = band[i, j+1]
  }
  H = tcrossprod(basis %*% chol2inv(chol(crossprod(basis) + spline$lambda * penalty)), basis)
  w = pmin(1, pmax(0, (t - (log(390) - 0.05)) / 0.1))
  w = w^2 * (3 - 2*w)
  H = w * H
  diag(H) = diag(H) + 1 - w
  for (offset in c(0, length(age))) {
    i = k + offset
    q[i, ] = H %*% q[i, ]
  }
  med = do.call(pmax, as.data.frame(q))
  ref = data.frame(Sex = rep(c("Female", "Male"), each = length(grid)), LogAge = rep(grid, 2),
                   Centile_500 = NA_real_)
  ref$Centile_500[ref$LogAge %in% age] = med
  list(reference = ref, adjusted = unname(adjusted))
}

calibrate_median = function(ref, data, breaks) {
  centers = (head(breaks, -1) + tail(breaks, -1)) / 2
  bin_median = function(value, age) {
    group = cut(age, breaks, labels = FALSE, include.lowest = TRUE)
    vapply(split(value, factor(group, levels = seq_along(centers))), median, numeric(1), na.rm = TRUE)
  }
  for (sex in c("Female", "Male")) {
    i = which(ref$Sex == sex)
    j = which(data$Sex == sex)
    shift = bin_median(data$Volume[j], data$LogAge[j]) - bin_median(ref$Centile_500[i], ref$LogAge[i])
    ok = is.finite(shift)
    x = centers[ok]
    fit = smooth.spline(x, shift[ok], w = ifelse(x <= log(280), 50, 1), df = 7)
    age = ref$LogAge[i]
    adjustment = predict(fit, age)$y
    adjustment[age < min(breaks) | age > max(breaks)] = 0
    ref$Centile_500[i] = ref$Centile_500[i] + adjustment
  }
  ref
}

bootstrap_sample = function(v, d) {
  prepare = function(x, measure, site = NULL) {
    out = data.frame(ClusterID = as.integer(x$Subject), x[c("Cohort", "Sex", "LogAge")])
    out$LogAge = as.numeric(sprintf("%.15g", x$LogAge))
    out$Volume = as.numeric(sprintf("%.15g", x[[measure]]))
    if (!is.null(site)) out$Site = x[[site]]
    out
  }
  data = list(WMV = prepare(v[v$Reference, ], "WMV"),
              fa_mean = prepare(d[d$FA_Reference, ], "fa_mean", "FA_Site"),
              md_mean = prepare(d[d$MD_Reference, ], "md_mean", "MD_Site"))
  roster = do.call(rbind, lapply(data, function(x) x[c("ClusterID", "Cohort", "Sex")]))
  roster = roster[!duplicated(roster$ClusterID), ]
  roster = roster[order(roster$ClusterID), ]
  modality = sapply(data, function(x) roster$ClusterID %in% x$ClusterID)
  colnames(modality) = c("WMV", "FA", "MD")
  available = apply(modality, 1, function(i) paste(colnames(modality)[i], collapse = "+"))
  group = paste(roster$Cohort, roster$Sex, available, sep = "|")
  strata = split(roster$ClusterID, factor(group, levels = sort(unique(group), method = "radix")))
  list(data = data, strata = unname(strata), n = nrow(roster))
}

bootstrap_fit = function(seed, sample_data, reference, breaks, grid) {
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  weight = integer(sample_data$n)
  for (id in sample_data$strata) {
    n = length(id)
    weight[id] = tabulate(sample.int(n, n, replace = TRUE), nbins = n)
  }
  curves = lapply(names(sample_data$data), function(region) {
    d = sample_data$data[[region]]
    d = d[rep(seq_len(nrow(d)), weight[d$ClusterID]), ]
    if (region == "WMV") {
      ref = reference
    } else {
      model_data = data.frame(Volume = d$Volume, LogAge = d$LogAge,
                              Sex = factor(substr(d$Sex, 1, 1), levels = c("F", "M")),
                              Site = droplevels(d$Site))
      fit = diffusion_median(model_data)
      d$Volume = fit$adjusted
      ref = fit$reference
    }
    calibrate_median(ref, d, breaks[[region]])
  })
  names(curves) = names(sample_data$data)
  landmark_ages(curves, grid, breaks)
}

landmark_ages = function(curves, grid, breaks) {
  ages = function(region) milestone_days(curves[[region]], grid, max(breaks[[region]]), region)
  WMV = ages("WMV")
  FA = ages("fa_mean")
  MD = ages("md_mean")
  cbind(MD_velocity = MD[, "Velocity"], FA_velocity = FA[, "Velocity"], WMV_velocity = WMV[, "Velocity"],
        WMV_maximum = WMV[, "Maximum"], FA_maximum = FA[, "Maximum"], MD_minimum = MD[, "Minimum"])
}

run_bootstrap = function(sample_data, reference, breaks, grid, n_boot = 1000) {
  set.seed(20261125, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  seeds = sample.int(.Machine$integer.max, n_boot)
  cores = min(6L, parallel::detectCores(), na.rm = TRUE)
  cl = parallel::makeCluster(cores)
  on.exit(parallel::stopCluster(cl))
  parallel::clusterExport(cl, c("fit_LOGNO", "diffusion_median", "calibrate_median", "bootstrap_fit",
                                "landmark_ages", "milestone_days", "milestone_curve", "birth_days"),
                          envir = environment())
  parallel::parLapplyLB(cl, seeds, bootstrap_fit, sample_data = sample_data,
                        reference = reference, breaks = breaks, grid = grid)
}

timing_summary = function(point, draws) {
  timing = function(ages) {
    cbind(ages[, 1] / 7, (ages[, 2:3] - birth_days) * 12 / 365,
          (ages[, 2] - ages[, 1]) / 7, (ages[, 3] - ages[, 2]) / 7, (ages[, 3] - ages[, 1]) / 7,
          (ages[, 4:6] - birth_days) / 365, (ages[, 5] - ages[, 4]) / 365,
          (ages[, 6] - ages[, 5]) / 365, (ages[, 6] - ages[, 4]) / 365)
  }
  measures = c("Mean MD", "Mean FA", "White Matter", "Mean FA minus Mean MD",
               "White Matter minus Mean FA", "White Matter minus Mean MD", "Mean MD < Mean FA < White Matter",
               "White Matter", "Mean FA", "Mean MD", "Mean FA maximum minus White Matter maximum",
               "Mean MD minimum minus Mean FA maximum", "Mean MD minimum minus White Matter maximum",
               "White Matter maximum < Mean FA maximum < Mean MD minimum")
  milestones = c(rep("Max absolute velocity", 3), rep("Max absolute velocity age difference", 3),
                 paste0("Max absolute velocity ordering (out of ", length(draws), ")"),
                 "Peak maximum", "Peak maximum", "Peak minimum", rep("Postnatal peak age difference", 3),
                 paste0("Postnatal peak ordering (out of ", length(draws), ")"))
  labels = function(x, orders = c("", "")) {
    s = paste0(sprintf("%.2f", x), c("GA", "mo", "mo", "wk", "wk", "wk", rep("", 6)))
    c(s[1:6], orders[1], s[7:12], orders[2])
  }
  do.call(rbind, lapply(sex_order, function(sex) {
    ages = do.call(rbind, lapply(draws, function(x) x[sex, ]))
    x = timing(ages)
    ci = apply(x, 2, quantile, probs = c(0.025, 0.975))
    orders = c(sum(x[, 4] > 0 & x[, 5] > 0), sum(x[, 10] > 0 & x[, 11] > 0))
    data.frame(Sex = sex, Milestone = milestones, Measurement = measures,
               PointEstimate = labels(timing(point)[sex, ], orders),
               CI95Lower = labels(ci[1, ]), CI95Upper = labels(ci[2, ]))
  }))
}

breaks = list(WMV = volume_breaks, fa_mean = dti_breaks$fa_mean, md_mean = dti_breaks$md_mean)
reference = external_reference$WMV[c("Sex", "LogAge", "Centile_500")]
sample_data = bootstrap_sample(volume_data, diffusion_data)
point = landmark_ages(curves[landmark_regions], grid, breaks)
draws = run_bootstrap(sample_data, reference, breaks, grid, n_boot = 1000)
Fig3_common_age_axis = timing_summary(point, draws)
write.csv(Fig3_common_age_axis, file.path(out_dir, "Fig3_common_age_axis.csv"), row.names = FALSE)


# Fig. 4b
message("Generating results for Fig. 4b | Macrostructural deviations")

disease_order = c("Healthy", "DWS", "Ventri", "Chiari", "HIE", "PWMI", "High Risk ASD",
                  "ASD", "ADHD", "ANX", "MDD", "EP", "SCZ", "BIPOLAR", "Epilepsy", "MCI", "AD", "PD")
global_regions = c(GMV = "GM", WMV = "WM", Ventricles = "Ventricles", CBM = "Cerebellum",
                   BS = "Brainstem", Subcortical = "Subcortical GM")
sub_regions = c(Thalamus.ProperTransformed = "Thalamus", CaudateTransformed = "Caudate",
                PutamenTransformed = "Putamen", PallidumTransformed = "Pallidum",
                HippocampusTransformed = "Hippocampus", AmygdalaTransformed = "Amygdala",
                Accumbens.areaTransformed = "Accumbens", VentralDCTransformed = "Ventral DC")
median_centile = function(d, regions) {
    d = d[d$Region %in% names(regions) & is.finite(d$Centile), ]
    pwmi = d[d$Sex == "Average", ]
    if (nrow(pwmi)) {
        d$Sex[d$Sex == "Average"] = "Female"
        pwmi$Sex = "Male"
        d = rbind(d, pwmi)
    }
    m = aggregate(Centile ~ Disease + Region + Sex, d, median)
    w = reshape(m, idvar = c("Disease", "Region"), timevar = "Sex", direction = "wide")
    w = w[order(match(w$Disease, disease_order), match(w$Region, names(regions))), ]
    data.frame(Disease = w$Disease, RegionName = unname(regions[w$Region]),
               MedianCentile_Female = w$Centile.Female, MedianCentile_Male = w$Centile.Male)
}
Fig4b = median_centile(volume_centiles, c(global_regions, sub_regions))
write.csv(Fig4b, file.path(out_dir, "Fig4b.csv"), row.names = FALSE)


# Fig. 4c
message("Generating results for Fig. 4c | Microstructural deviations")

dti_regions = c("FA (Mean)", "FA (Median)", "MD (Mean)", "MD (Median)")
dti = subset(diffusion_centiles, Region %in% dti_regions & is.finite(Centile))
scans = unique(dti$ScanID)
idx = match(dti$ScanID, scans)
n_regions = tabulate(idx[!duplicated(dti[c("ScanID", "Region")])], length(scans))
dti = dti[n_regions[idx] == 4 & tabulate(idx)[idx] == 4, ]
Fig4c = median_centile(dti, setNames(dti_regions, dti_regions))
write.csv(Fig4c, file.path(out_dir, "Fig4c.csv"), row.names = FALSE)


# Fig. 5b
message("Generating results for Fig. 5b | Normative deviation index scores")

combine_centiles = function(global, sub, dti) {
    key = function(x) paste(x$Disease, x$Sex, x$CrossModalID, sep = "|")
    visit = paste(key(dti), sprintf("%.17g", dti$LogAge))
    first = !duplicated(visit)
    anchor = dti[first, ]
    visit_id = match(visit, visit[first])
    subjects = unique(key(anchor))
    subject_id = match(key(anchor), subjects)
    closest = function(x) {
        group = factor(match(key(x), subjects), levels = seq_along(subjects))
        rows = split(seq_len(nrow(x)), group)
        lapply(seq_len(nrow(anchor)), function(i) {
            k = rows[[subject_id[i]]]
            age = x$LogAge[k]
            k[age == age[which.min(abs(age - anchor$LogAge[i]))]]
        })
    }
    g = closest(global)
    s = closest(sub)
    keep = lengths(g) > 0 & lengths(s) > 0
    align = function(x, rows) {
        a = x[unlist(rows[keep], use.names = FALSE), ]
        a$LogAge = rep(anchor$LogAge[keep], lengths(rows[keep]))
        a
    }
    d = dti[keep[visit_id] & !duplicated(paste(visit_id, dti$Region)), ]
    combined = rbind(align(global, g), align(sub, s), d)
    combined$AnalysisID = combined$CrossModalID
    group = key(combined)
    members = unique(data.frame(group, Subject = combined$Subject))
    pooled = group %in% members$group[duplicated(members$group)]
    combined$Subject = as.character(combined$Subject)
    combined$Subject[pooled] = as.character(combined$CrossModalID[pooled])
    combined
}

calculate_NDI = function(x, by_sex = FALSE) {
    cols = c("Disease", if (by_sex) "Sex", "AnalysisID")
    key = do.call(paste, c(x[cols], sep = "|"))
    first = !duplicated(key)
    id = match(key, key[first])
    n = tabulate(id)
    scores = x[first, c(cols, "Subject")]
    scores$NDI = sqrt(as.vector(rowsum(qnorm(x$Centile)^2, id, reorder = FALSE)) / n)
    age = x$LogAge[order(id, x$LogAge, method = "radix")]
    start = cumsum(n) - n
    scores$LogAge = (age[start + (n+1L)%/%2L] + age[start + (n+2L)%/%2L]) / 2
    scores[order(match(scores$Disease, disease_order), scores$AnalysisID, method = "radix"), ]
}

NDI_permutation_test = function(scores, n_perm = 10000) {
    set.seed(20260612, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
    groups = setdiff(unique(scores$Disease), "Healthy")
    tests = lapply(groups, function(dx) {
        cases = scores$Disease == dx
        age = range(scores$LogAge[cases])
        controls = scores$Disease == "Healthy" & scores$LogAge >= age[1] & scores$LogAge <= age[2]
        x = scores$NDI[cases]
        y = scores$NDI[controls]
        nx = length(x)
        ny = length(y)
        observed = median(x) - median(y)
        values = c(x, y)
        ord = order(values, method = "radix")
        sorted = values[ord]
        ranks = order(ord, method = "radix")
        mid_x = (nx + 1:2) %/% 2
        mid_y = (ny + 1:2) %/% 2
        k = seq_len(nx)
        hits = 0
        for (i in seq_len(n_perm)) {
            selected = which(sample.int(nx + ny) <= nx)
            r = sort.int(ranks[selected], method = "radix")
            other = mid_y + findInterval(mid_y - 1L, r - k)
            delta = mean(sorted[r[mid_x]]) - mean(sorted[other])
            hits = hits + (delta >= observed)
        }
        data.frame(Disease = dx, n_disease = nx, n_healthy = ny, median_disease = median(x),
                   median_healthy = median(y), p_perm = (hits + 1) / (n_perm + 1))
    })
    do.call(rbind, tests)
}

cols = c("Disease", "Sex", "Subject", "AnalysisID", "CrossModalID", "LogAge", "Region", "Centile")
v = volume_centiles[is.finite(volume_centiles$Centile), cols]
global = v[v$Region %in% names(global_regions), ]
sub = v[v$Region %in% setdiff(names(sub_regions), "VentralDCTransformed"), ]
dti = dti[, cols]
combined = combine_centiles(global[global$Region != "Subcortical", ], sub, dti)
domains = list(Global = global, Subcortical = sub, DTI = dti, Combined = combined)
Fig5b_NDI_score = list()
Fig5b_permutation_test = list()
for (domain in names(domains)) {
    x = domains[[domain]]
    scores = calculate_NDI(x, by_sex = TRUE)
    tests = NDI_permutation_test(calculate_NDI(x))
    Fig5b_NDI_score[[domain]] = data.frame(Domain = domain, scores[c("Disease", "Sex", "Subject", "NDI")], row.names = NULL)
    Fig5b_permutation_test[[domain]] = data.frame(Domain = domain, tests, row.names = NULL)
}
Fig5b_NDI_score = do.call(rbind, Fig5b_NDI_score)
Fig5b_permutation_test = do.call(rbind, Fig5b_permutation_test)
write.csv(Fig5b_NDI_score, file.path(out_dir, "Fig5b_NDI_score.csv"), row.names = FALSE)
write.csv(Fig5b_permutation_test, file.path(out_dir, "Fig5b_permutation_test.csv"), row.names = FALSE)

  }
}
