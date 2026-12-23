#!/usr/bin/env Rscript
# Parallel CLI fitter for the Per-Participant NS_E2 2 x 2 x 2 Factorial Comparison
# (5 participants: BB [3000], EM [1800], MB [600], NS [3000], WN [1200] x 8 models = 40 CFG_BYSS fits)
#
# Usage:
#   Rscript dcircmix/scripts/fit_2x2x2_per_participant.R all
#   Rscript dcircmix/scripts/fit_2x2x2_per_participant.R --lane A   # BB (3000), EM (1800) = 4800 trials (16 fits)
#   Rscript dcircmix/scripts/fit_2x2x2_per_participant.R --lane B   # NS (3000), WN (1200), MB (600) = 4800 trials (24 fits)
#   Rscript dcircmix/scripts/fit_2x2x2_per_participant.R BB MB [--models VP_Swap_Guess ...]

here::i_am("dcircmix/scripts/fit_2x2x2_per_participant.R")
source(here::here("dcircmix", "scripts", "factorial_2x2x2_helpers.R"))

ensure_circmix_module()
p_bundles <- load_ns_per_participant_data()
all_pids  <- names(p_bundles)

args <- commandArgs(trailingOnly = TRUE)
model_filter <- NULL
if ("--models" %in% args) {
  m_idx <- which(args == "--models")[1L]
  model_filter <- args[(m_idx + 1L):length(args)]
  args <- if (m_idx > 1L) args[1L:(m_idx - 1L)] else character(0)
}

if (length(args) < 1L || identical(args[1L], "all")) {
  target_pids <- all_pids
} else if (identical(args[1L], "--lane")) {
  if (length(args) < 2L) stop("--lane requires A or B")
  lane <- toupper(args[2L])
  target_pids <- if (lane == "A") {
    c("BB", "EM")
  } else if (lane == "B") {
    c("NS", "WN", "MB")
  } else {
    stop("Unknown lane: ", lane, " (use A or B)")
  }
} else {
  target_pids <- toupper(args)
}

unknown_pids <- setdiff(target_pids, all_pids)
if (length(unknown_pids) > 0L) {
  stop("Unknown participant(s): ", paste(unknown_pids, collapse = ", "),
       "\nValid options: ", paste(all_pids, collapse = ", "))
}

mcmc_root <- here::here("dcircmix", "outputs", "mcmc", "by_participant")
dir.create(mcmc_root, showWarnings = FALSE, recursive = TRUE)

cat(sprintf("[%s] NS_E2 Per-Participant 2x2x2 Fitter | Participants (%d): %s | Budget: CFG_BYSS (4x2000x5)\n",
            format(Sys.time(), "%H:%M:%S"), length(target_pids), paste(target_pids, collapse = ", ")))
flush.console()

for (pid in target_pids) {
  pobj  <- p_bundles[[pid]]
  specs <- get_participant_factorial_specs(pobj, cfg = CFG_BYSS)
  target_models <- if (is.null(model_filter)) names(specs) else model_filter
  bad_m <- setdiff(target_models, names(specs))
  if (length(bad_m) > 0L) {
    stop("Unknown model id(s): ", paste(bad_m, collapse = ", "))
  }

  pid_dir <- file.path(mcmc_root, pid)
  cat(sprintf("[%s] --- Participant %s (id=%d, %d sess, N=%d) | Queueing %d model(s) ---\n",
              format(Sys.time(), "%H:%M:%S"), pid, pobj$id_num, pobj$n_sessions,
              pobj$nTrials_total, length(target_models)))
  flush.console()

  for (mid in target_models) {
    sp  <- specs[[mid]]
    res <- run_or_load_factorial_model(sp, mcmc_dir = pid_dir, use_cached_mcmc = TRUE, n_cores = 4L)
    mcmc_unw <- unwrap_mu_mcmc(res$mcmc)
    conv <- summarize_convergence(mcmc_unw, sp$label)
    cat(sprintf(
      "[%s] %-4s %-18s | cache=%-5s | %5.1fm | Max_Rhat=%.4f (%s) | Min_ESS=%.0f (%s)\n",
      format(Sys.time(), "%H:%M:%S"), pid, mid, as.character(res$from_cache),
      if (!is.null(res$elapsed_sec)) res$elapsed_sec / 60 else NA_real_,
      conv$Max_Rhat, conv$Worst_Rhat_Param, conv$Min_ESS, conv$Worst_ESS_Param
    ))
    flush.console()
  }
}

cat(sprintf("[%s] All queued NS_E2 per-participant 2x2x2 models complete!\n", format(Sys.time(), "%H:%M:%S")))
