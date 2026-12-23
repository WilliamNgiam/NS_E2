#!/usr/bin/env Rscript
# Parallel CLI runner for Pooled By-Set-Size Swap + Guess (VP and/or EP)
# Pooled across all 5 NS_E2 participants at each Set Size 1..6 (1,600 trials/set-size; CFG_BYSS)
#
# Usage examples:
#   Rscript dcircmix/scripts/fit_byss_vp_swap_guess.R --dry-run
#   Rscript dcircmix/scripts/fit_byss_vp_swap_guess.R --family VP --setsizes 6,1,2
#   Rscript dcircmix/scripts/fit_byss_vp_swap_guess.R --family VP --setsizes 5,4,3
#   Rscript dcircmix/scripts/fit_byss_vp_swap_guess.R --family EP --setsizes 1,2,3,4,5,6
#   Rscript dcircmix/scripts/fit_byss_vp_swap_guess.R --family both --setsizes 1,2,3,4,5,6

suppressPackageStartupMessages({
  library(here)
})

here::i_am("dcircmix/scripts/fit_byss_vp_swap_guess.R")
source(here::here("dcircmix", "scripts", "factorial_2x2x2_helpers.R"))

args <- commandArgs(trailingOnly = TRUE)

parse_arg_value <- function(flag, default = NULL) {
  hit <- which(args == flag)
  if (length(hit) > 0L && hit[1L] < length(args)) return(args[hit[1L] + 1L])
  pref <- paste0(flag, "=")
  hit2 <- grep(paste0("^", pref), args, value = TRUE)
  if (length(hit2) > 0L) return(sub(paste0("^", pref), "", hit2[1L]))
  default
}

dry_run     <- "--dry-run" %in% args
force_refit <- "--force" %in% args
ss_arg      <- parse_arg_value("--setsizes", "1,2,3,4,5,6")
fam_arg     <- toupper(parse_arg_value("--family", "VP"))
n_cores     <- as.integer(parse_arg_value("--cores", "4"))

target_ss <- as.integer(strsplit(ss_arg, ",", fixed = TRUE)[[1L]])
stopifnot(all(target_ss %in% 1:6))
target_fams <- if (fam_arg == "BOTH") c("VP", "EP") else if (fam_arg %in% c("VP", "EP")) fam_arg else stop("Unknown --family: ", fam_arg)

ensure_circmix_module()
dobj <- load_ns_factorial_data()
specs_map <- list(
  VP = get_byss_swap_guess_specs(dobj, is_vp = TRUE,  cfg = CFG_BYSS),
  EP = get_byss_swap_guess_specs(dobj, is_vp = FALSE, cfg = CFG_BYSS)
)

mcmc_dir <- here::here("dcircmix", "outputs", "mcmc")

cat(sprintf(
  "[%s] NS_E2 By-Set-Size CLI | Family: [%s] | Set sizes: [%s] | N/SS=%d | Budget: %d x (%d+%d+%dx%d) | Cores: %d\n",
  format(Sys.time(), "%H:%M:%S"), paste(target_fams, collapse = ","), paste(target_ss, collapse = ","),
  dobj$ss_blocks$ss1$nTrials, CFG_BYSS$n_chains, CFG_BYSS$n_adapt, CFG_BYSS$n_burnin,
  CFG_BYSS$n_samples, CFG_BYSS$n_thin, n_cores
))
flush.console()

if (dry_run) {
  for (fam in target_fams) {
    for (k in target_ss) {
      sp <- specs_map[[fam]][[k]]
      p  <- file.path(mcmc_dir, paste0(sp$label, "_mcmc.rds"))
      cat(sprintf("  [%s target] SS%d (%d trials, %s): cached=%s\n",
                  fam, k, sp$data_jags$nTrials, basename(p), file.exists(p)))
    }
  }
  quit(save = "no", status = 0L)
}

t_all <- proc.time()
for (fam in target_fams) {
  for (k in target_ss) {
    sp  <- specs_map[[fam]][[k]]
    res <- run_or_load_factorial_model(
      spec            = sp,
      mcmc_dir        = mcmc_dir,
      use_cached_mcmc = !force_refit,
      n_cores         = n_cores
    )
    mcmc_unw <- unwrap_mu_mcmc(res$mcmc)
    conv     <- summarize_convergence(mcmc_unw, sp$display)
    dm       <- do.call(rbind, mcmc_unw)
    tau_str  <- if (sp$is_vp) sprintf("tau = %.1f | ", median(dm[, "tau"])) else ""
    cat(sprintf(
      "[%s] [%s SS%d] Max_Rhat = %.4f (%s) | Min_ESS = %.0f | sigma = %.3f | %spSwap = %.3f | pGuess = %.3f | %.1f min (cache=%s)\n",
      format(Sys.time(), "%H:%M:%S"), fam, k, conv$Max_Rhat, conv$Worst_Rhat_Param, conv$Min_ESS,
      median(dm[, "sigma"]), tau_str,
      if (k >= 2L) median(dm[, "pSwap"]) else 0.0,
      median(dm[, "pGuess"]),
      res$elapsed_sec / 60, res$from_cache
    ))
    flush.console()
  }
}

cat(sprintf("\n[%s] All requested NS_E2 By-Set-Size models finished in %.1f min.\n",
            format(Sys.time(), "%H:%M:%S"), (proc.time() - t_all)[["elapsed"]] / 60))
