# Usage:
# source("your_working_path/brainchart_main.R")
#
# All subject IDs in healthy_NDI_reference.RData and example_clinical_data.RData
# have been replaced with randomly generated identifiers.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
  library(grid)
})

script_file = tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
if (is.null(script_file)) {
  script_file = sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))[1]
}
script_dir = if (length(script_file) && !is.na(script_file)) dirname(normalizePath(script_file)) else getwd()
args = commandArgs(trailingOnly = TRUE)
option = function(key, default=NULL) {
  i = which(args == key)
  if (!length(i)) return(default)
  if (length(i) != 1 || i == length(args) || startsWith(args[i+1],"--"))
    stop("Expected one value after ", key)
  args[i+1]
}
flags = c("--reference-only","--all-examples","--clinical","--reference","--controls","--out")
if (any(!args[startsWith(args,"--")] %in% flags)) stop("Unknown option. See brainchart/README.md")
local_path = option("--reference")
clinical_path = option("--clinical")
control_path = option("--controls")
if (!is.null(clinical_path) && "--all-examples" %in% args) stop("Choose clinical CSV or examples")
if (!is.null(local_path) && is.null(control_path) && !"--reference-only" %in% args)
  stop("Provide --controls with independent healthy controls for a local NDI comparison")
output_dir = option("--out", file.path(script_dir, "test_brainchart"))
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

source(file.path(script_dir, "brainchart_functions.R"))

refdir = file.path(script_dir, "..", "normative_reference")
load(file.path(refdir, "volume_reference_variables.RData"))
load(file.path(script_dir, "disease_age_range_map.RData"))
if (is.null(local_path)) {
  load(file.path(refdir, "diffusion_reference_variables.RData"))
  diffusion_display = c(DTI_ref_region_calibrated_list_FA, DTI_ref_region_calibrated_list_MD)
} else {
  refs = readRDS(local_path)
  stopifnot(identical(names(refs), c(names(volume_ref_list), "FA (Mean)", "FA (Median)", "MD (Mean)", "MD (Median)")))
  volume_ref_list = refs[names(volume_ref_list)]
  diffusion_display = refs[setdiff(names(refs), names(volume_ref_list))]
  # The original interpolation clamps to the nearest endpoint. Avoid extrapolating new fits.
  check_support = function(x) {
    for (k in intersect(names(attr(refs,"methods")), names(volume_ref_list))) {
      for (sx in c("Female","Male")) {
        ref = volume_ref_list[[k]]
        ages = ref$LogAge[ref$Sex == sx & is.finite(ref$Centile_500)]
        observed = log(x$PostConceptionDays[substr(x$Sex,1,1)==substr(sx,1,1)])
        if (any(observed < min(ages) | observed > max(ages), na.rm=TRUE))
          stop("Ages outside local support for ", k, " in ", sx)
      }
    }
  }
}
close_device = dev.cur() == 1L
if (close_device) pdf(NULL)


# Normative trajectories
message("Plotting normative centile trajectories")

for (measure_name in names(volume_ref_list)) {

  p = plot_one_volume_normative_curve(
    data = volume_ref_list[[measure_name]],
    measure_name = measure_name
  )

  if (measure_name %in% global_measure_names) {
    measure_group = "global"
  } else if (measure_name %in% subcortical_measure_names) {
    measure_group = "subcortical"
  } else {
    stop(paste("Unknown measure:", measure_name))
  }

  out_file = file.path(
    output_dir,
    paste0(measure_group, "_", measure_name, "_ref.png")
  )

  ggsave(
    filename = out_file,
    plot = p,
    width = 12,
    height = 5,
    dpi = 300,
    units = "in"
  )
}


for (k in names(diffusion_display)) {
  d = diffusion_display[[k]]
  d = d[is.finite(d$Centile_005), ]
  p = plot_one_volume_normative_curve(d, k)
  ggsave(file.path(output_dir, paste0(gsub("[^A-Za-z]+", "_", k), "ref.png")),
         plot=p, width=12, height=5, dpi=300, units="in")
}

if (!("--reference-only" %in% args)) {
  read_cohort = function(path) {
    d = read.csv(path, stringsAsFactors=FALSE, colClasses=c(Subject="character",AnalysisID="character"))
    required = c("Subject","Group","Sex","PostConceptionDays","GM","WM","Ventricles","BS",
                 "CBM_Cortex","CBM_WM",unlist(volume_columns[subcortical_measure_names]))
    missing = setdiff(required, names(d))
    if (length(missing)) stop("Missing columns: ", paste(missing, collapse=", "))
    if (!nrow(d) || anyNA(d$Subject) || anyNA(d$Group) || any(!nzchar(d$Group)) ||
        any(!d$Sex %in% c("Female","Male","F","M")) ||
        any(!is.finite(d$PostConceptionDays) | d$PostConceptionDays <= 0))
      stop("Check subject, group, sex and age in ", path)
    if (!is.null(local_path)) check_support(d)
    d
  }
  if (is.null(control_path)) {
    load(file.path(script_dir, "healthy_NDI_reference.RData"))
  } else {
    controls = read_cohort(control_path)
    if (!all(controls$Group=="Healthy")) stop("Controls must have Group=Healthy")
    control_scores = compute_volume_centile_scores(controls, volume_ref_list, volume_columns)
    healthy_NDI_global = compute_user_volume_NDI(control_scores,global_measure_names)
    healthy_NDI_subcortical = compute_user_volume_NDI(control_scores,subcortical_measure_names[1:7])
  }
  if (is.null(clinical_path)) {
    load(file.path(script_dir, "example_clinical_data.RData"))
    groups = list(example_clinical_data_DWS)
    if ("--all-examples" %in% args)
      groups = c(groups,list(example_clinical_data_AD,example_clinical_data_ADHD,example_clinical_data_HighRiskASD))
  } else {
    cases = read_cohort(clinical_path)
    if (any(cases$Group=="Healthy")) stop("Supply healthy controls separately using --controls")
    groups = split(cases, cases$Group)
  }
  for (user_clinical_data in groups) {
  if (!is.null(local_path)) check_support(user_clinical_data)
  group_key = unique(as.character(user_clinical_data$Group))
  if (!grepl("^[[:alnum:]][[:alnum:] _.-]*$", group_key))
    stop("Use a simple alphanumeric group name, spaces, underscores, periods or hyphens")
  if (!group_key %in% names(disease_age_range_map)) {
    limits = range(log(user_clinical_data$PostConceptionDays)) + c(-.1,.1)
    ticks = seq(limits[1],limits[2],length.out=5)
    disease_age_range_map[[group_key]] = list(age_range="custom",x_min=limits[1],x_max=limits[2],
        breaks=ticks,labels=paste0(round(exp(ticks)), " d"))
  }
  message("Clinical group: ", group_key)
  # Clinical data
  message("Plotting clinical data")

  user_clinical_data = add_derived_volume_variables(user_clinical_data)

  for (measure_name in names(volume_ref_list)) {

    if (measure_name %in% global_measure_names) {
      measure_group = "global"
    } else if (measure_name %in% subcortical_measure_names) {
      measure_group = "subcortical"
    }

    p = plot_one_volume_clinical_overlay(
      ref_data = volume_ref_list[[measure_name]],
      measure_name = measure_name,
      user_clinical_data = user_clinical_data,
      volume_columns = volume_columns,
      disease_age_range_map = disease_age_range_map,
      disease_color = "#44AA99"
    )

    safe_measure_name = gsub("[^A-Za-z0-9_\\-]+", "_", measure_name)
    disease_name = unique(user_clinical_data$Group)

    out_file = file.path(
      output_dir,
      paste0(
        disease_name,
        "_",
        measure_group,
        "_",
        safe_measure_name,
        ".png"
      )
    )

    ggsave(
      filename = out_file,
      plot = p,
      width = 12,
      height = 5,
      dpi = 300,
      units = "in"
    )
  }


  # Individual centile scores
  message("Calculating individual centile scores")

  volume_centile_scores = compute_volume_centile_scores(
    user_clinical_data = user_clinical_data,
    volume_ref_list = volume_ref_list,
    volume_columns = volume_columns
  )

  median_centile_table = summarize_volume_median_centile(
    volume_centile_scores = volume_centile_scores
  )

  median_centile_table$Measurement = factor(
    median_centile_table$Measurement,
    levels = names(volume_ref_list)
  )

  median_centile_table = median_centile_table[order(median_centile_table$Measurement), ]

  median_centile_table$Measurement = as.character(median_centile_table$Measurement)

  print(median_centile_table)

  disease_name = unique(user_clinical_data$Group)

  write.csv(
    median_centile_table,
    file = file.path(output_dir, paste0(disease_name, "_median_centile_table.csv")),
    row.names = FALSE
  )


  # Normative deviation index
  message("Calculating normative deviation index scores")

  user_NDI_global = compute_user_volume_NDI(
    volume_centile_scores = volume_centile_scores,
    measure_names = global_measure_names
  )

  user_NDI_subcortical = compute_user_volume_NDI(
    volume_centile_scores = volume_centile_scores,
    measure_names = subcortical_measure_names[1:7]
  )

  global_violin_out = plot_user_NDI_violin(
    user_NDI = user_NDI_global,
    healthy_NDI = healthy_NDI_global
  )

  subcortical_violin_out = plot_user_NDI_violin(
    user_NDI = user_NDI_subcortical,
    healthy_NDI = healthy_NDI_subcortical
  )

  write.csv(
    user_NDI_global,
    file = file.path(output_dir, paste0(disease_name, "_global_NDI.csv")),
    row.names = FALSE
  )

  write.csv(
    user_NDI_subcortical,
    file = file.path(output_dir, paste0(disease_name, "_subcortical_NDI.csv")),
    row.names = FALSE
  )

  ggplot2::ggsave(
    filename = file.path(output_dir, paste0(disease_name, "_global_NDI_violin.png")),
    plot = global_violin_out$plot,
    width = 5.8,
    height = 5.8,
    units = "in",
    dpi = 300,
    bg = "white"
  )

  ggplot2::ggsave(
    filename = file.path(output_dir, paste0(disease_name, "_subcortical_NDI_violin.png")),
    plot = subcortical_violin_out$plot,
    width = 5.8,
    height = 5.8,
    units = "in",
    dpi = 300,
    bg = "white"
  )

}

}
if (close_device) invisible(dev.off())
