#!/usr/bin/env Rscript
# Parallel CLI fitter for the Pooled NS_E2 2 x 2 x 2 Factorial Comparison (dcircmix + dcircmix_vp)
# (9,600 pooled trials across 5 participants; CFG_POOLED: 4 x [1000 adapt + 3000 burnin + 2500 x thin 6])
#
# Usage:
#   Rscript dcircmix/scripts/fit_2x2x2_factorial_models.R all
#   Rscript dcircmix/scripts/fit_2x2x2_factorial_models.R --lane A   # 6 faster/medium models
#   Rscript dcircmix/scripts/fit_2x2x2_factorial_models.R --lane B   # EP_Swap_Guess + VP_Swap_Guess
#   Rscript dcircmix/scripts/fit_2x2x2_factorial_models.R <model_id_1> [model_id_2 ...]

here::i_am("dcircmix/scripts/fit_2x2x2_factorial_models.R")
source(here::here("dcircmix", "scripts", "factorial_2x2x2_helpers.R"))

ensure_circmix_module()
dobj  <- load_ns_factorial_data()
specs <- get_factorial_2x2x2_specs(dobj)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L || identical(args[1L], "all")) {
  target_ids <- names(specs)
} else if (identical(args[1L], "--lane")) {
  if (length(args) < 2L) stop("--lane requires A or B")
  lane <- toupper(args[2L])
  target_ids <- if (lane == "A") {
    c("EP_NoSwap_NoGuess", "EP_NoSwap_Guess", "VP_NoSwap_NoGuess", "VP_NoSwap_Guess",
      "EP_Swap_NoGuess", "VP_Swap_NoGuess")
  } else if (lane == "B") {
    c("EP_Swap_Guess", "VP_Swap_Guess")
  } else {
    stop("Unknown lane: ", lane, " (use A or B)")
  }
} else {
  target_ids <- args
}

unknown <- setdiff(target_ids, names(specs))
if (length(unknown) > 0L) {
  stop("Unknown model id(s): ", paste(unknown, collapse = ", "),
       "\nValid options: ", paste(names(specs), collapse = ", "))
}

cat(sprintf("[%s] NS_E2 Pooled 2x2x2 Fitter (N=%d) | Queueing %d model(s): %s\n",
            format(Sys.time(), "%H:%M:%S"), dobj$nTrials_total, length(target_ids), paste(target_ids, collapse = ", ")))
flush.console()

for (id in target_ids) {
  sp  <- specs[[id]]
  res <- run_or_load_factorial_model(sp, use_cached_mcmc = TRUE, n_cores = 4L)
  mcmc_unw <- unwrap_mu_mcmc(res$mcmc)
  conv <- summarize_convergence(mcmc_unw, sp$id)
  cat(sprintf(
    "[%s] %-20s | cache=%-5s | %5.1fm | Max_Rhat=%.4f (%s) | Min_ESS=%.0f (%s)\n",
    format(Sys.time(), "%H:%M:%S"), sp$id, as.character(res$from_cache),
    if (!is.null(res$elapsed_sec)) res$elapsed_sec / 60 else NA_real_,
    conv$Max_Rhat, conv$Worst_Rhat_Param, conv$Min_ESS, conv$Worst_ESS_Param
  ))
  flush.console()
}

cat(sprintf("[%s] All queued NS_E2 pooled 2x2x2 factorial models complete!\n", format(Sys.time(), "%H:%M:%S")))
