# Adapter for the study functions in BrainChart_analysis.R.
build_reference <- function(mode, output, files, refdir) {
  if (file.exists(output)) stop("Choose a new output file")
  load(file.path(refdir, "volume_reference_variables.RData"))
  references <- c(volume_ref_list, readRDS(file.path(refdir, "diffusion_scoring.rds")))
  labels <- c(setNames(volume_regions, names(volume_ref_list)), setNames(names(dti_regions), dti_regions))
  stopifnot(identical(names(labels), names(references)))
  tables <- lapply(files, function(path) {
    x <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    if (anyDuplicated(names(x)) || !all(c("PostConceptionDays","Sex","Group") %in% names(x)))
      stop(path, " requires unique columns including PostConceptionDays, Sex and Group")
    if (!nrow(x) || anyNA(x$Group) || any(x$Group != "Healthy"))
      stop("Only Group=Healthy rows can be used for calibration")
    x$Sex <- c(F="Female", M="Male", Female="Female", Male="Male")[as.character(x$Sex)]
    if (anyNA(x$Sex) || !is.numeric(x$PostConceptionDays) ||
        any(!is.finite(x$PostConceptionDays) | x$PostConceptionDays <= 0))
      stop("Check age in days and sex in ", path)
    x$LogAge <- log(x$PostConceptionDays)
    if (!any(names(references) %in% names(x))) stop("No recognized measurement columns in ", path)
    x
  })
  selected <- intersect(names(references), unique(unlist(lapply(tables, names))))
  methods <- character()
  for (k in selected) {
    message("Processing ", k)
    region <- labels[[k]]
    diffusion <- region %in% names(dti_regions)
    d <- do.call(rbind, lapply(tables, function(x) {
      if (!k %in% names(x)) return(NULL)
      y <- x[[k]]
      if (all(is.na(y))) return(NULL)
      if (!is.numeric(y) || any(!is.na(y) & (!is.finite(y) | y <= 0)))
        stop("Expected positive measurements or NA for ", k)
      if (diffusion && any(if (startsWith(region, "fa")) y > 1 else y < 0.01 | y > 10, na.rm=TRUE))
        stop("Check units for ", k)
      site <- if (diffusion && mode == "fit") x[["Site"]] else rep("baseline", nrow(x))
      if (is.null(site)) stop("Diffusion fitting requires Site with a baseline level")
      a <- data.frame(Sex=x$Sex, LogAge=x$LogAge, Volume=y, Site=as.character(site))
      a[!is.na(y), ]
    }))
    if (!nrow(as.data.frame(d)) || length(unique(d$Sex)) != 2)
      stop("Need measurements from both sexes for ", k)
    ref <- references[[k]]
    fit_new <- mode == "fit" && (diffusion || region %in% names(model_orders))
    if (fit_new) {
      d[[region]] <- d$Volume
      if (diffusion) {
        if (anyNA(d$Site) || any(!nzchar(d$Site)) || !"baseline" %in% d$Site)
          stop("Specify a Site for each row and designate the reference site as baseline")
        d$FA_Site <- d$MD_Site <- relevel(factor(d$Site), "baseline")
        d$FA_Reference <- d$MD_Reference <- TRUE
        fit <- fit_dti(d, region)
        ref <- fit$reference
        d$Volume <- fit$observed
      } else {
        ref <- fit_volume(d, region)
      }
    }
    # Use the original scoring branch for both structural and diffusion data.
    # Restrict calibration to observed ages with reference support in each sex.
    spans <- lapply(c("Female","Male"), function(s) {
      x <- ref$LogAge[ref$Sex == s & is.finite(ref$Centile_500)]
      if (length(x) < 2) stop("Insufficient reference coverage for ", k)
      rows <- d$Sex == s
      if (any(d$LogAge[rows] < min(x)-1e-9 | d$LogAge[rows] > max(x)+1e-9) && !fit_new)
        stop(k, " contains ages outside the published reference")
      range(d$LogAge[rows])
    })
    if (any(d$LogAge < 4.98 | d$LogAge > 10.38))
      stop("Age outside the study calibration bins for ", k)
    breaks <- calibration_breaks(d$LogAge)
    if (length(breaks) < 5) stop("Too few age bins for ", k)
    calibrated <- calibrate_region(ref, d, breaks)
    for (i in 1:2) {
      s <- c("Female","Male")[i]
      outside <- ref$Sex == s & (ref$LogAge < spans[[i]][1] | ref$LogAge > spans[[i]][2])
      if (fit_new) calibrated[outside,centile_columns] <- NA_real_ else
        calibrated[outside,centile_columns] <- ref[outside,centile_columns]
      inside <- ref$Sex == s & !outside & is.finite(ref$Centile_500)
      spread <- function(x) x$Centile_750[inside] - x$Centile_250[inside]
      if (sum(inside)<2 || any(!is.finite(spread(calibrated)) | spread(calibrated)<=0))
        stop("Unusable calibrated spread for ", k, " in ", s, ". Check data coverage.")
    }
    references[[k]] <- calibrated
    methods[k] <- if (fit_new) "fit and calibrate" else "calibrate"
  }
  attr(references,"methods") <- methods
  dir.create(dirname(output), recursive=TRUE, showWarnings=FALSE)
  saveRDS(references, output)
  print(methods)
  message("Saved aggregate reference grids to ", output, ". Unlisted measures retain the published grids.")
}
