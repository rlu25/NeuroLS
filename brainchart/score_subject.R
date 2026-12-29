# One visit, one structural segmentation and/or four WM diffusion summaries.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% 4:5)
root <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])))
refdir <- file.path(root, "normative_reference")
source(file.path(root, "step2_centile_scoring", "brainchart_functions.R"))
load(file.path(refdir, "volume_reference_variables.RData"))
diffusion <- readRDS(file.path(refdir, "diffusion_scoring.rds"))
all_refs <- c(volume_ref_list, diffusion)
if (length(args) == 5L) {
  local_refs <- readRDS(args[5])
  stopifnot(identical(names(local_refs), names(all_refs)))
  all_refs <- local_refs
}
input <- read.csv(args[1], stringsAsFactors = FALSE)
sex <- switch(args[2], F = "Female", M = "Male", stop("Sex must be F or M"))
days <- as.numeric(args[3])
age <- log(days)
out <- args[4]
values <- setNames(input$Value, input$Measure)
stopifnot(all(names(values) %in% names(all_refs)), !anyDuplicated(names(values)))
regions <- intersect(names(all_refs), names(values))
domains <- list(Global = global_measure_names,
                Subcortical = setdiff(subcortical_measure_names, "Ventral-DC"),
                Diffusion = names(diffusion))
domains <- domains[vapply(domains, function(x) all(x %in% regions), logical(1))]
if (length(domains) == 3) domains$Combined <- unlist(domains, use.names = FALSE)

curves <- lapply(all_refs[regions], function(d) {
  d <- d[d$Sex == sex & is.finite(d$Centile_500), ]
  d[order(d$LogAge), ]
})
score <- function(k) {
  ref <- curves[[k]]
  x <- values[[k]]
  grid <- get_volume_centile_grid(ref)
  status <- "ok"
  p <- NA_real_
  if (age < min(ref$LogAge) - 1e-10 || age > max(ref$LogAge) + 1e-10) {
    status <- "outside_age_range"
  } else if (!is.finite(x) || x <= 0) {
    status <- "missing_or_zero"
  } else {
    q <- vapply(ref[grid$centile_cols], function(y)
      approx(ref$LogAge, y, xout = age, rule = 2)$y, numeric(1))
    p <- estimate_centile_from_curve(x, q, grid$p_grid)
    if (!is.finite(p)) status <- "unscorable" else if (x < min(q)) {
      status <- "below_0.5th"
    } else if (x > max(q)) status <- "above_99.5th"
  }
  unit <- if (startsWith(k, "FA (")) "unitless" else if (startsWith(k, "MD (")) "10^-3 mm2/s" else "mm3"
  data.frame(Measure = k, Value = x, Unit = unit, Sex = sex, PostConceptionDays = days,
             Centile = p, Percentile = 100*p, Z_score = qnorm(p), Status = status)
}
scores <- do.call(rbind, lapply(regions, score))
z <- setNames(scores$Z_score, scores$Measure)
ndi <- do.call(rbind, lapply(names(domains), function(k) {
  v <- z[domains[[k]]]
  data.frame(Domain = k, N_used = sum(is.finite(v)), N_required = length(v),
             NDI = if (all(is.finite(v))) sqrt(mean(v^2)) else NA_real_)
}))
if (!any(is.finite(z))) stop("No scorable measures. Check the age, segmentation and units.")
if (!dir.exists(out)) dir.create(out, recursive = TRUE)
if (length(list.files(out, all.files = TRUE, no.. = TRUE))) stop("Output directory must be empty")
write.csv(scores[1:3], file.path(out, "regional_measurements.csv"), row.names = FALSE)
write.csv(scores, file.path(out, "individual_centiles.csv"), row.names = FALSE)
write.csv(ndi, file.path(out, "individual_NDI.csv"), row.names = FALSE)

titles <- c(GMV="Cortical gray matter", WMV="Cerebral white matter",
            CBM="Cerebellum", BS="Brainstem", Subcortical="Total subcortical gray matter",
            "Ventral-DC"="Ventral diencephalon")
draw <- function(keys, filename) {
  if (!length(keys)) return()
  pdf(file.path(out, filename), width = 10, height = 6, useDingbats = FALSE)
  on.exit(dev.off())
  par(mar = c(4.4, 5, 4.6, 1.5), las = 1, family = "Helvetica")
  for (k in keys) {
    row <- scores[scores$Measure == k, ]
    ref <- curves[[k]]
    x <- ref$LogAge
    factor <- if (row$Unit == "mm3") 1000 else 1
    y <- row$Value / factor
    cols <- sprintf("Centile_%03d", c(5,25,250,500,750,975,995))
    q <- as.matrix(ref[cols])/factor
    axis_label <- switch(row$Unit, mm3 = "Volume (mL)", unitless = "Fractional anisotropy",
                         "Mean diffusivity (10^-3 mm²/s)")
    title <- if (k %in% names(titles)) titles[[k]] else k
    if (k %in% subcortical_measure_names) title <- paste(title, "(bilateral mean)")
    plot(range(x), range(q, if (is.finite(row$Centile)) y, finite = TRUE),
         type="n", xaxt="n", xlab="Age", ylab=axis_label, bty="l", col.axis="#364c60")
    axis(1, at=log(c(161,259,259+365*c(0.5,2,5,10,20,40,80))),
         labels=c("23 wk","Birth","6 mo","2 y","5 y","10 y","20 y","40 y","80 y"), cex.axis=.86)
    for (i in 1:3) polygon(c(x,rev(x)), c(q[,i],rev(q[,8-i])),
                            col=c("#eaf3f6","#cbe5eb","#91ccd5")[i], border=NA)
    abline(v=log(259), col="#708a94", lty=3)
    lines(x,q[,4],col="#14596c",lwd=2)
    if (is.finite(row$Centile)) {
      segments(age,par("usr")[3],age,y,col="#a6442b",lty=2)
      points(age,y,pch=21,cex=1.65,bg="#c94023",col="white",lwd=1.3)
    }
    mtext(title,3,adj=0,line=2.6,font=2,cex=1.22,col="#173c51")
    result <- if (row$Status == "ok") sprintf("Percentile %.2f",row$Percentile) else
      gsub("_"," ",row$Status)
    mtext(sprintf("%s   |   %g days since conception   |   %s", sex, days, result),
          3,adj=0,line=1.2,col="#97371e")
    mtext("Reference bands   0.5-99.5%   /   2.5-97.5%   /   25-75%      Solid line   median      Point   individual",
          3,adj=0,line=.1,cex=.8,col="#364c60")
  }
}
invisible(draw(intersect(names(volume_ref_list), regions), "structural_normative_curves.pdf"))
invisible(draw(intersect(names(diffusion), regions), "diffusion_normative_curves.pdf"))
print(ndi, row.names=FALSE)
message("Saved BrainChart results in ", out)
