# Shared data-preparation, jags-circmix (EP + VP) runner, exact vectorized R
# likelihood mirror, information-criterion, Bayes-factor, PPC, and geometry
# helpers for the NS_E2 (Masked Gabor Orientation) 2 x 2 x 2 Factorial Comparison
# and Pooled By-Set-Size VP / Swap / Guess Geometry Analysis:
#   Precision (EP vs. VP shared tau) x Swaps (No-Swap vs. Swap) x Guessing (No-Guess vs. Guess)

suppressPackageStartupMessages({
  library(rjags)
  library(tidyverse)
  library(coda)
  library(here)
  library(parallel)
  library(digest)
})

# Core orientation stimulus discretization (matching existing NS dcircmix fits)
N_STIMULI     <- 72L
BIN_INTERVALS <- seq(0, pi, length.out = N_STIMULI + 1L)
MU_TRUTH      <- BIN_INTERVALS[-(N_STIMULI + 1L)]
Q_IDX         <- as.integer(floor(N_STIMULI / 4L)) + 1L  # pi/4 = 45 deg reflection anchor

# Canonical pooled MCMC budget (matching pooled_PureSwap & pooled_SwapGuess caches)
CFG_POOLED <- list(
  n_chains  = 4L,
  n_adapt   = 1000L,
  n_burnin  = 3000L,
  n_samples = 2500L,
  n_thin    = 6L
)

# Canonical 3,000-trial MCMC budget (matching existing 3,000-trial NS By-Set-Size fits)
CFG_BYSS <- list(
  n_chains  = 4L,
  n_adapt   = 1000L,
  n_burnin  = 3000L,
  n_samples = 2000L,
  n_thin    = 5L
)

# Canonical NS_E2 participant table (identified by filename prefix; CSV col 1 `id` is
# unreliable because process_raw_MAT_to_CSV.m used ceil(fileIdx/5) with uneven sessions)
NS_PARTICIPANTS <- tibble::tibble(
  id_num = 1:5,
  pid    = c("BB", "EM", "MB", "NS", "WN")
)

# Exact half-Cauchy(scale = 50 rad^-2) prior density at tau = 0: 2 / (pi * 50)
TAU_PRIOR_SCALE <- 50.0
TAU_PRIOR_AT_0  <- 2.0 / (pi * TAU_PRIOR_SCALE)

# Auto-build (if needed) and load local jags-circmix module without sudo
ensure_circmix_module <- function(circmix_mod_dir = here::here("jags-circmix")) {
  circmix_so_path <- file.path(circmix_mod_dir, "circmix.so")
  src_files <- list.files(file.path(circmix_mod_dir, "src"), recursive = TRUE, full.names = TRUE)
  src_mtime <- max(file.info(c(src_files, file.path(circmix_mod_dir, "Makefile")))$mtime, na.rm = TRUE)
  needs_build <- !file.exists(circmix_so_path) || (file.info(circmix_so_path)$mtime < src_mtime)
  if (!needs_build) {
    load_try <- try(rjags::load.module("circmix", path = circmix_mod_dir), silent = TRUE)
    if (inherits(load_try, "try-error")) needs_build <- TRUE
  }
  if (needs_build) {
    message("Compiling custom JAGS module in: ", circmix_mod_dir)
    stopifnot(system2("make", args = c("-C", shQuote(circmix_mod_dir), "clean")) == 0L)
    stopifnot(system2("make", args = c("-C", shQuote(circmix_mod_dir))) == 0L)
    rjags::load.module("circmix", path = circmix_mod_dir)
  }
  rjags::load.module("dic")
  invisible(circmix_mod_dir)
}

angle_to_bin <- function(x) {
  idx <- max.col(-abs(outer(x, BIN_INTERVALS, "-")), ties.method = "first")
  ifelse(idx == (N_STIMULI + 1L), 1L, idx)
}

# Build canonical set-size blocks & JAGS data lists for any subset of NS trials (pooled or 1 participant)
build_ns_trial_bundle <- function(rawData) {
  prepare_setsize_block <- function(df_sub, set_size_val) {
    set_size_val <- as.integer(set_size_val)
    k_nt         <- set_size_val - 1L
    n_trials     <- nrow(df_sub)
    target_rad   <- df_sub$target
    response_rad <- df_sub$response * pi / 180
    error_deg    <- df_sub$error

    target_idx <- angle_to_bin(target_rad)
    if (k_nt == 0L) {
      s_mat <- matrix(target_idx, nrow = n_trials, ncol = 1L)
    } else {
      nt_cols <- paste0("nontarget_", seq_len(k_nt))
      nt_mat  <- as.matrix(df_sub[, nt_cols, drop = FALSE])
      nt_idx  <- matrix(1L, nrow = n_trials, ncol = k_nt)
      for (j in seq_len(k_nt)) {
        nt_idx[, j] <- angle_to_bin(nt_mat[, j])
      }
      s_mat <- cbind(target_idx, nt_idx)
      if (k_nt > 1L) {
        for (t in seq_len(n_trials)) {
          vals      <- nt_mat[t, ]
          circ_dist <- pmin(abs(target_rad[t] - vals), pi - abs(target_rad[t] - vals))
          ord       <- order(c(0, circ_dist))
          s_mat[t, ] <- s_mat[t, ord]
        }
      }
    }
    storage.mode(s_mat) <- "integer"

    list(
      set_size   = set_size_val,
      nTrials    = as.integer(n_trials),
      s          = s_mat,
      y          = as.numeric(response_rad),
      error_deg  = as.numeric(error_deg),
      target_rad = as.numeric(target_rad)
    )
  }

  ss_blocks <- lapply(1:6, function(k) {
    prepare_setsize_block(rawData %>% dplyr::filter(setsize == k), k)
  })
  names(ss_blocks) <- paste0("ss", 1:6)

  nTrials_total <- sum(vapply(ss_blocks, `[[`, integer(1L), "nTrials"))
  ss_trial_vec  <- as.integer(unlist(lapply(1:6, function(k) rep(k, ss_blocks[[k]]$nTrials)), use.names = FALSE))
  y_pooled      <- as.numeric(unlist(lapply(ss_blocks, `[[`, "y"), use.names = FALSE))

  s_pooled <- matrix(1L, nrow = nTrials_total, ncol = 6L)
  row_off  <- 0L
  for (k in 1:6) {
    blk <- ss_blocks[[k]]
    idx <- (row_off + 1L):(row_off + blk$nTrials)
    s_pooled[idx, seq_len(k)] <- blk$s
    row_off <- row_off + blk$nTrials
  }
  storage.mode(s_pooled) <- "integer"

  # Exact unified JAGS data list (matches existing pooled_PureSwap & pooled_SwapGuess cache_sig!)
  data_unified_jags <- list(
    nTrials  = as.integer(nTrials_total),
    nStimuli = as.integer(N_STIMULI),
    muTruth  = MU_TRUTH,
    q_idx    = as.integer(Q_IDX),
    setSize  = ss_trial_vec,
    s        = s_pooled,
    y        = y_pooled
  )

  # Set-size-blocked JAGS data list (eliminates dummy mu_t nodes in VP Swap models)
  data_blocked_jags <- list(
    nStimuli = as.integer(N_STIMULI),
    muTruth  = MU_TRUTH,
    q_idx    = as.integer(Q_IDX)
  )
  for (k in 1:6) {
    blk <- ss_blocks[[k]]
    data_blocked_jags[[paste0("n", k)]] <- blk$nTrials
    data_blocked_jags[[paste0("s", k)]] <- if (k == 1L) as.integer(blk$s[, 1L]) else blk$s
    data_blocked_jags[[paste0("y", k)]] <- blk$y
  }

  list(
    rawData           = rawData,
    ss_blocks         = ss_blocks,
    nTrials_total     = nTrials_total,
    ss_trial_vec      = ss_trial_vec,
    y_pooled          = y_pooled,
    s_pooled          = s_pooled,
    data_unified_jags = data_unified_jags,
    data_blocked_jags = data_blocked_jags
  )
}

# Load pooled NS_E2 dataset into exact canonical structures (deterministic sorted file order)
load_ns_factorial_data <- function(data_dir = here::here("data", "csv_data")) {
  dataFiles <- sort(list.files(data_dir, pattern = "\\.csv$", full.names = TRUE))
  col_names_ns <- c(
    "id", "session", "trial", "setsize", "target",
    "nontarget_1", "nontarget_2", "nontarget_3", "nontarget_4", "nontarget_5",
    "response", "error"
  )
  pid_lookup <- setNames(NS_PARTICIPANTS$id_num, NS_PARTICIPANTS$pid)
  rawData <- purrr::map_dfr(dataFiles, function(f) {
    df  <- readr::read_csv(f, col_names = col_names_ns, na = "NaN", show_col_types = FALSE)
    pid <- sub("_.*$", "", basename(f))
    if (!pid %in% names(pid_lookup)) {
      stop("Unexpected participant prefix in filename: ", basename(f))
    }
    df$id      <- as.integer(pid_lookup[[pid]])
    df$pid     <- pid
    df$session <- as.integer(sub("^.*_S([0-9]+)\\.csv$", "\\1", basename(f)))
    df
  })
  b <- build_ns_trial_bundle(rawData)
  b$n_sessions <- length(dataFiles)
  b$n_subjects <- length(unique(rawData$pid))
  b
}

# Load all NS_E2 participants individually (identified strictly by filename prefix)
load_ns_per_participant_data <- function(data_dir = here::here("data", "csv_data")) {
  dataFiles <- sort(list.files(data_dir, pattern = "\\.csv$", full.names = TRUE))
  col_names_ns <- c(
    "id", "session", "trial", "setsize", "target",
    "nontarget_1", "nontarget_2", "nontarget_3", "nontarget_4", "nontarget_5",
    "response", "error"
  )
  pid_lookup <- setNames(NS_PARTICIPANTS$id_num, NS_PARTICIPANTS$pid)
  raw_with_pid <- purrr::map_dfr(dataFiles, function(f) {
    df  <- readr::read_csv(f, col_names = col_names_ns, na = "NaN", show_col_types = FALSE)
    pid <- sub("_.*$", "", basename(f))
    if (!pid %in% names(pid_lookup)) {
      stop("Unexpected participant prefix in filename: ", basename(f))
    }
    df$id        <- as.integer(pid_lookup[[pid]])
    df$pid       <- pid
    df$file_name <- basename(f)
    df$session   <- as.integer(sub("^.*_S([0-9]+)\\.csv$", "\\1", basename(f)))
    df
  })
  found_pids <- sort(unique(raw_with_pid$pid))
  stopifnot(identical(found_pids, NS_PARTICIPANTS$pid))

  bundles <- lapply(seq_len(nrow(NS_PARTICIPANTS)), function(i) {
    pid_num  <- NS_PARTICIPANTS$id_num[i]
    pid_code <- NS_PARTICIPANTS$pid[i]
    sub_df   <- raw_with_pid %>% dplyr::filter(pid == pid_code)
    n_sess   <- dplyr::n_distinct(sub_df$file_name)
    sess_ids <- sort(unique(sub_df$session))
    b        <- build_ns_trial_bundle(sub_df %>% dplyr::select(-pid, -file_name))
    b$id_num     <- pid_num
    b$pid        <- pid_code
    b$n_sessions <- n_sess
    b$sessions   <- sess_ids
    b
  })
  names(bundles) <- NS_PARTICIPANTS$pid
  bundles
}

jitter_simplex <- function(p) {
  p <- p * exp(0.15 * rnorm(length(p)))
  p <- pmax(p, 1e-6)
  p / sum(p)
}

init_mu_raw <- function() {
  mr <- rep(NA_real_, N_STIMULI)
  mr[2:N_STIMULI] <- MU_TRUTH[2:N_STIMULI] + 0.05 * rnorm(N_STIMULI - 1L)
  mr[Q_IDX] <- min(max(mr[Q_IDX], 0.05), pi / 2 - 0.05)
  mr
}

init_pcomp_noswap_guess <- function() {
  bases <- list(
    c(0.97, 0.03), c(0.92, 0.08), c(0.86, 0.14),
    c(0.80, 0.20), c(0.74, 0.26), c(0.68, 0.32)
  )
  mat <- matrix(0.0, nrow = 6L, ncol = 2L)
  for (k in 1:6) mat[k, ] <- jitter_simplex(bases[[k]])
  mat
}

strip_jags_comments <- function(lines) {
  cleaned <- trimws(sub("#.*$", "", lines))
  cleaned[nzchar(cleaned)]
}

unwrap_mu_mcmc <- function(mcmc_obj) {
  n_ch <- length(mcmc_obj)
  for (j in 2:N_STIMULI) {
    pname <- paste0("mu[", j, "]")
    for (c_idx in seq_len(n_ch)) {
      vals <- mcmc_obj[[c_idx]][, pname]
      mcmc_obj[[c_idx]][, pname] <-
        MU_TRUTH[j] + atan2(sin(2 * (vals - MU_TRUTH[j])), cos(2 * (vals - MU_TRUTH[j]))) / 2
    }
  }
  mcmc_obj
}

# Build canonical model specifications for all 8 cells of the 2 x 2 x 2 factorial cube
get_factorial_2x2x2_specs <- function(dobj, model_dir = here::here("dcircmix", "models")) {
  specs <- list()

  # Cell 1: EP x No-Swap x No-Guess
  specs$EP_NoSwap_NoGuess <- list(
    id             = "EP_NoSwap_NoGuess",
    display        = "EP: No-Swap, No-Guess",
    short_label    = "EP / No-Swap / No-Guess",
    precision      = "Fixed (EP)",
    swaps          = "No-Swap",
    guessing       = "No-Guess",
    is_vp          = FALSE,
    has_swap       = FALSE,
    has_guess      = FALSE,
    label          = "pooled_EP_NoSwap_NoGuess_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_EP_NoSwap_NoGuess_dcircmix_jags.txt"),
    data_jags      = dobj$data_unified_jags,
    monitor_params = c("mu", "sigma", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502701L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.9),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 9100L + as.integer(chain)
      )
    }
  )

  # Cell 2: EP x No-Swap x Guess (Zhang & Luck, 2008)
  specs$EP_NoSwap_Guess <- list(
    id             = "EP_NoSwap_Guess",
    display        = "EP: No-Swap, Guess",
    short_label    = "EP / No-Swap / Guess",
    precision      = "Fixed (EP)",
    swaps          = "No-Swap",
    guessing       = "Guess",
    is_vp          = FALSE,
    has_swap       = FALSE,
    has_guess      = TRUE,
    label          = "pooled_EP_NoSwap_Guess_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_EP_NoSwap_Guess_dcircmix_jags.txt"),
    data_jags      = dobj$data_unified_jags,
    monitor_params = c("mu", "sigma", "pMem", "pGuess", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502702L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.9),
        pComp     = init_pcomp_noswap_guess(),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 9200L + as.integer(chain)
      )
    }
  )

  # Cell 3: EP x Swap x No-Guess (REUSES existing pooled_PureSwap_dcircmix_mcmc.rds!)
  specs$EP_Swap_NoGuess <- list(
    id             = "EP_Swap_NoGuess",
    display        = "EP: Swap, No-Guess",
    short_label    = "EP / Swap / No-Guess",
    precision      = "Fixed (EP)",
    swaps          = "Swap",
    guessing       = "No-Guess",
    is_vp          = FALSE,
    has_swap       = TRUE,
    has_guess      = FALSE,
    label          = "pooled_PureSwap_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_PureSwap_dcircmix_jags.txt"),
    data_jags      = dobj$data_unified_jags,
    monitor_params = c("mu", "sigma", "pMem", "pSwap",
                       "omega2", "omega3", "omega4", "omega5", "omega6", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502601L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.9),
        pComp2    = jitter_simplex(c(0.92, 0.08)),
        pComp3    = jitter_simplex(c(0.85, 0.15)),
        wSwap3    = jitter_simplex(rep(1 / 2, 2)),
        pComp4    = jitter_simplex(c(0.76, 0.24)),
        wSwap4    = jitter_simplex(rep(1 / 3, 3)),
        pComp5    = jitter_simplex(c(0.68, 0.32)),
        wSwap5    = jitter_simplex(rep(1 / 4, 4)),
        pComp6    = jitter_simplex(c(0.60, 0.40)),
        wSwap6    = jitter_simplex(rep(1 / 5, 5)),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 5000L + as.integer(chain)
      )
    }
  )

  # Cell 4: EP x Swap x Guess (REUSES existing pooled_SwapGuess_dcircmix_mcmc.rds!)
  specs$EP_Swap_Guess <- list(
    id             = "EP_Swap_Guess",
    display        = "EP: Swap, Guess",
    short_label    = "EP / Swap / Guess",
    precision      = "Fixed (EP)",
    swaps          = "Swap",
    guessing       = "Guess",
    is_vp          = FALSE,
    has_swap       = TRUE,
    has_guess      = TRUE,
    label          = "pooled_SwapGuess_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_SwapGuess_dcircmix_jags.txt"),
    data_jags      = dobj$data_unified_jags,
    monitor_params = c("mu", "sigma", "pMem", "pSwap", "pGuess",
                       "omega1", "omega2", "omega3", "omega4", "omega5", "omega6", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502602L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.9),
        pComp1    = jitter_simplex(c(0.98, 0.02)),
        pComp2    = jitter_simplex(c(0.92, 0.04, 0.04)),
        pComp3    = jitter_simplex(c(0.84, 0.08, 0.08)),
        wSwap3    = jitter_simplex(rep(1 / 2, 2)),
        pComp4    = jitter_simplex(c(0.76, 0.12, 0.12)),
        wSwap4    = jitter_simplex(rep(1 / 3, 3)),
        pComp5    = jitter_simplex(c(0.68, 0.16, 0.16)),
        wSwap5    = jitter_simplex(rep(1 / 4, 4)),
        pComp6    = jitter_simplex(c(0.60, 0.20, 0.20)),
        wSwap6    = jitter_simplex(rep(1 / 5, 5)),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 6000L + as.integer(chain)
      )
    }
  )

  # Cell 5: VP x No-Swap x No-Guess (van den Berg et al., 2012, 2014 VP-A)
  specs$VP_NoSwap_NoGuess <- list(
    id             = "VP_NoSwap_NoGuess",
    display        = "VP: No-Swap, No-Guess",
    short_label    = "VP / No-Swap / No-Guess",
    precision      = "Variable (VP)",
    swaps          = "No-Swap",
    guessing       = "No-Guess",
    is_vp          = TRUE,
    has_swap       = FALSE,
    has_guess      = FALSE,
    label          = "pooled_VP_NoSwap_NoGuess_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_VP_NoSwap_NoGuess_dcircmix_jags.txt"),
    data_jags      = dobj$data_unified_jags,
    monitor_params = c("mu", "sigma", "tau", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502705L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.6),
        tau       = runif(1, 10, 60),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 9500L + as.integer(chain)
      )
    }
  )

  # Cell 6: VP x No-Swap x Guess (van den Berg et al., 2014 VP + Guessing)
  specs$VP_NoSwap_Guess <- list(
    id             = "VP_NoSwap_Guess",
    display        = "VP: No-Swap, Guess",
    short_label    = "VP / No-Swap / Guess",
    precision      = "Variable (VP)",
    swaps          = "No-Swap",
    guessing       = "Guess",
    is_vp          = TRUE,
    has_swap       = FALSE,
    has_guess      = TRUE,
    label          = "pooled_VP_NoSwap_Guess_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_VP_NoSwap_Guess_dcircmix_jags.txt"),
    data_jags      = dobj$data_unified_jags,
    monitor_params = c("mu", "sigma", "tau", "pMem", "pGuess", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502706L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.6),
        tau       = runif(1, 10, 60),
        pComp     = init_pcomp_noswap_guess(),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 9600L + as.integer(chain)
      )
    }
  )

  # Cell 7: VP x Swap x No-Guess (VP-A + Swaps)
  specs$VP_Swap_NoGuess <- list(
    id             = "VP_Swap_NoGuess",
    display        = "VP: Swap, No-Guess",
    short_label    = "VP / Swap / No-Guess",
    precision      = "Variable (VP)",
    swaps          = "Swap",
    guessing       = "No-Guess",
    is_vp          = TRUE,
    has_swap       = TRUE,
    has_guess      = FALSE,
    label          = "pooled_VP_Swap_NoGuess_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_VP_Swap_NoGuess_dcircmix_jags.txt"),
    data_jags      = dobj$data_blocked_jags,
    monitor_params = c("mu", "sigma", "tau", "pMem", "pSwap",
                       "omega2", "omega3", "omega4", "omega5", "omega6", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502707L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.6),
        tau       = runif(1, 10, 60),
        pComp2    = jitter_simplex(c(0.95, 0.05)),
        pComp3    = jitter_simplex(c(0.90, 0.10)),
        wSwap3    = jitter_simplex(rep(1 / 2, 2)),
        pComp4    = jitter_simplex(c(0.84, 0.16)),
        wSwap4    = jitter_simplex(rep(1 / 3, 3)),
        pComp5    = jitter_simplex(c(0.78, 0.22)),
        wSwap5    = jitter_simplex(rep(1 / 4, 4)),
        pComp6    = jitter_simplex(c(0.72, 0.28)),
        wSwap6    = jitter_simplex(rep(1 / 5, 5)),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 9700L + as.integer(chain)
      )
    }
  )

  # Cell 8: VP x Swap x Guess (Full Encompassing Model)
  specs$VP_Swap_Guess <- list(
    id             = "VP_Swap_Guess",
    display        = "VP: Swap, Guess",
    short_label    = "VP / Swap / Guess",
    precision      = "Variable (VP)",
    swaps          = "Swap",
    guessing       = "Guess",
    is_vp          = TRUE,
    has_swap       = TRUE,
    has_guess      = TRUE,
    label          = "pooled_VP_Swap_Guess_dcircmix",
    model_file     = file.path(model_dir, "memoryReproductionNS_VP_Swap_Guess_dcircmix_jags.txt"),
    data_jags      = dobj$data_blocked_jags,
    monitor_params = c("mu", "sigma", "tau", "pMem", "pSwap", "pGuess",
                       "omega1", "omega2", "omega3", "omega4", "omega5", "omega6", "deviance"),
    cfg            = CFG_POOLED,
    seed_base      = 502708L,
    inits_fn       = function(chain = 1L) {
      list(
        mu_raw    = init_mu_raw(),
        sigma     = runif(6, 0.1, 0.6),
        tau       = runif(1, 10, 60),
        pComp1    = jitter_simplex(c(0.98, 0.02)),
        pComp2    = jitter_simplex(c(0.94, 0.03, 0.03)),
        pComp3    = jitter_simplex(c(0.88, 0.06, 0.06)),
        wSwap3    = jitter_simplex(rep(1 / 2, 2)),
        pComp4    = jitter_simplex(c(0.82, 0.09, 0.09)),
        wSwap4    = jitter_simplex(rep(1 / 3, 3)),
        pComp5    = jitter_simplex(c(0.76, 0.12, 0.12)),
        wSwap5    = jitter_simplex(rep(1 / 4, 4)),
        pComp6    = jitter_simplex(c(0.70, 0.15, 0.15)),
        wSwap6    = jitter_simplex(rep(1 / 5, 5)),
        .RNG.name = "base::Mersenne-Twister",
        .RNG.seed = 9800L + as.integer(chain)
      )
    }
  )

  specs
}

# Build canonical 8-model 2 x 2 x 2 specs for one individual participant (3,000 trials)
get_participant_factorial_specs <- function(pobj,
                                            pid_code = pobj$pid,
                                            pid_num = pobj$id_num,
                                            cfg = CFG_BYSS,
                                            model_dir = here::here("dcircmix", "models")) {
  base_specs <- get_factorial_2x2x2_specs(pobj, model_dir = model_dir)
  pid_num    <- as.integer(pid_num)
  seed_off   <- 10000L * pid_num

  lapply(base_specs, function(sp) {
    sp$pid       <- pid_code
    sp$pid_num   <- pid_num
    sp$label     <- sprintf("%s_%s_dcircmix", pid_code, sp$id)
    sp$cfg       <- cfg
    sp$seed_base <- sp$seed_base + seed_off
    base_inits   <- sp$inits_fn
    is_vp_flag   <- sp$is_vp
    sp$inits_fn  <- local({
      fn  <- base_inits
      off <- seed_off
      vp  <- is_vp_flag
      function(chain = 1L) {
        out <- fn(chain = chain)
        out$.RNG.seed <- as.integer(out$.RNG.seed) + off
        if (vp) out$tau <- runif(1, 3, 60)
        out
      }
    })
    sp
  })
}

# Build canonical By-Set-Size JAGS data list for a single set size k (1..6)
make_byss_data_jags <- function(dobj, k) {
  k   <- as.integer(k)
  blk <- dobj$ss_blocks[[k]]
  out <- list(
    s        = blk$s,
    y        = blk$y,
    muTruth  = MU_TRUTH,
    q_idx    = as.integer(Q_IDX),
    nTrials  = blk$nTrials,
    nStimuli = as.integer(N_STIMULI)
  )
  if (k >= 3L) {
    out$maxPresented <- k
    out$nSwap        <- as.integer(k - 1L)
  }
  out
}

# Build canonical 6-model By-Set-Size specs (SS1..SS6) for VP / Swap / Guess or EP / Swap / Guess
get_byss_swap_guess_specs <- function(dobj,
                                      is_vp = TRUE,
                                      cfg = CFG_BYSS,
                                      model_dir = here::here("dcircmix", "models")) {
  pcomp_base <- if (is_vp) {
    list(
      c(0.98, 0.02),
      c(0.94, 0.03, 0.03),
      c(0.88, 0.06, 0.06),
      c(0.82, 0.09, 0.09),
      c(0.76, 0.12, 0.12),
      c(0.70, 0.15, 0.15)
    )
  } else {
    list(
      c(0.98, 0.02),
      c(0.92, 0.04, 0.04),
      c(0.84, 0.08, 0.08),
      c(0.76, 0.12, 0.12),
      c(0.68, 0.16, 0.16),
      c(0.60, 0.20, 0.20)
    )
  }

  specs <- lapply(1:6, function(k) {
    mf <- if (is_vp) {
      if (k == 1L) {
        file.path(model_dir, "memoryReproductionNSBySetSize_VP_Swap_Guess_ss1_dcircmix_jags.txt")
      } else if (k == 2L) {
        file.path(model_dir, "memoryReproductionNSBySetSize_VP_Swap_Guess_ss2_dcircmix_jags.txt")
      } else {
        file.path(model_dir, "memoryReproductionNSBySetSize_VP_Swap_Guess_dcircmix_jags.txt")
      }
    } else {
      if (k == 1L) {
        file.path(model_dir, "memoryReproductionNSBySetSize_SwapGuess_ss1_dcircmix_jags.txt")
      } else if (k == 2L) {
        file.path(model_dir, "memoryReproductionNSBySetSize_SwapGuess_ss2_dcircmix_jags.txt")
      } else {
        file.path(model_dir, "memoryReproductionNSBySetSize_SwapGuess_dcircmix_jags.txt")
      }
    }

    mon <- if (is_vp) {
      if (k == 1L) {
        c("mu", "sigma", "tau", "omega", "pMem", "pGuess", "deviance")
      } else {
        c("mu", "sigma", "tau", "omega", "pMem", "pSwap", "pGuess", "deviance")
      }
    } else {
      if (k == 1L) {
        c("mu", "sigma", "omega", "pMem", "pGuess", "deviance")
      } else {
        c("mu", "sigma", "omega", "pMem", "pSwap", "pGuess", "deviance")
      }
    }

    inits_fn_k <- local({
      kk     <- k
      vp_flg <- is_vp
      pc_b   <- pcomp_base[[k]]
      function(chain = 1L) {
        out <- list(
          mu_raw    = init_mu_raw(),
          sigma     = if (vp_flg) runif(1, 0.08, 0.6) else runif(1, 0.1, 0.9),
          pComp     = jitter_simplex(pc_b),
          .RNG.name = "base::Mersenne-Twister",
          .RNG.seed = (if (vp_flg) 9100L else 8000L) + 100L * kk + as.integer(chain)
        )
        if (vp_flg) out$tau <- runif(1, 5, 60)
        if (kk >= 3L) out$wSwap <- jitter_simplex(rep(1 / (kk - 1L), kk - 1L))
        out
      }
    })

    list(
      id             = sprintf("byss_ss%d_%s", k, if (is_vp) "VP_Swap_Guess" else "SwapGuess"),
      setsize        = as.integer(k),
      display        = sprintf("By-SS %d: %s / Swap / Guess", k, if (is_vp) "VP" else "EP"),
      short_label    = sprintf("SS%d (%s / Swap / Guess)", k, if (is_vp) "VP" else "EP"),
      precision      = if (is_vp) "Variable (VP)" else "Fixed (EP)",
      swaps          = "Swap",
      guessing       = "Guess",
      is_vp          = is_vp,
      has_swap       = TRUE,
      has_guess      = TRUE,
      label          = sprintf("byss_ss%d_%s_dcircmix", k, if (is_vp) "VP_Swap_Guess" else "SwapGuess"),
      model_file     = mf,
      data_jags      = make_byss_data_jags(dobj, k),
      monitor_params = mon,
      cfg            = cfg,
      seed_base      = (if (is_vp) 90000L else 80000L) + as.integer(k),
      inits_fn       = inits_fn_k
    )
  })
  names(specs) <- paste0("ss", 1:6)
  specs
}

# Exact pointwise log-likelihood evaluator for a single By-Set-Size model (EP or VP)
eval_byss_model_loglik <- function(mcmc_obj, spec, blk, n_draws = 1000L) {
  th <- extract_thinned_draws(mcmc_obj, n_draws)
  dm <- th$draws
  S  <- nrow(dm)
  k  <- as.integer(spec$setsize)
  mu_cols <- paste0("mu[", seq_len(N_STIMULI), "]")
  om_nms  <- if (k >= 2L) paste0("omega[", seq_len(k), "]") else NULL

  ll_k <- matrix(0.0, nrow = S, ncol = blk$nTrials)
  lq_k <- matrix(0.0, nrow = S, ncol = blk$nTrials)

  for (s_i in seq_len(S)) {
    mu_v  <- dm[s_i, mu_cols]
    sig_v <- dm[s_i, "sigma"]
    w_mem <- if (k == 1L) 1.0 else dm[s_i, om_nms]
    pg    <- if (spec$has_guess) dm[s_i, "pGuess"] else 0.0
    res   <- if (spec$is_vp) {
      eval_draw_ss_vp_logdens(mu_v, sig_v, dm[s_i, "tau"], w_mem, pg, blk$y, blk$s)
    } else {
      eval_draw_ss_ep_logdens(mu_v, sig_v, w_mem, pg, blk$y, blk$s)
    }
    ll_k[s_i, ] <- res$log_lik
    lq_k[s_i, ] <- res$log_q
  }

  list(
    log_lik  = ll_k,
    log_q    = lq_k,
    chain_id = th$chain_id,
    draws    = dm
  )
}

# Exact deviance evaluated at posterior mean for a single By-Set-Size model (EP or VP)
eval_D_at_posterior_mean_byss <- function(mcmc_obj, spec, blk) {
  dm <- do.call(rbind, mcmc_obj)
  k  <- as.integer(spec$setsize)
  mu_bar <- vapply(seq_len(N_STIMULI), function(j) {
    summarize_half_circle(dm[, paste0("mu[", j, "]")], is_anchor = (j == 1L))$mean
  }, numeric(1L))
  sig_b <- mean(dm[, "sigma"])
  w_b   <- if (k == 1L) 1.0 else colMeans(dm[, paste0("omega[", seq_len(k), "]"), drop = FALSE])
  pg_b  <- if (spec$has_guess) mean(dm[, "pGuess"]) else 0.0
  res   <- if (spec$is_vp) {
    eval_draw_ss_vp_logdens(mu_bar, sig_b, mean(dm[, "tau"]), w_b, pg_b, blk$y, blk$s)
  } else {
    eval_draw_ss_ep_logdens(mu_bar, sig_b, w_b, pg_b, blk$y, blk$s)
  }
  -2 * sum(res$log_lik)
}

# Parallel rjags runner using hash-verified caches in dcircmix/outputs/mcmc/
run_or_load_factorial_model <- function(spec,
                                        mcmc_dir = here::here("dcircmix", "outputs", "mcmc"),
                                        circmix_mod_dir = here::here("jags-circmix"),
                                        use_cached_mcmc = TRUE,
                                        n_cores = NULL) {
  dir.create(mcmc_dir, showWarnings = FALSE, recursive = TRUE)
  mcmc_path <- file.path(mcmc_dir, paste0(spec$label, "_mcmc.rds"))

  cache_sig <- digest::digest(list(
    model_code = strip_jags_comments(readLines(spec$model_file, warn = FALSE)),
    data_hash  = digest::digest(spec$data_jags),
    monitor    = sort(spec$monitor_params),
    module     = "circmix",
    mcmc_cfg   = unlist(spec$cfg)
  ), algo = "sha256")

  if (use_cached_mcmc && file.exists(mcmc_path)) {
    cached <- readRDS(mcmc_path)
    if (is.list(cached) && identical(cached$cache_sig, cache_sig)) {
      message(sprintf("[%s] Loaded hash-verified cache: %s (elapsed=%.1f min)",
                      spec$id, basename(mcmc_path),
                      if (!is.null(cached$elapsed_sec)) cached$elapsed_sec / 60 else NA_real_))
      return(list(mcmc = cached$mcmc, elapsed_sec = cached$elapsed_sec, from_cache = TRUE))
    }
    message(sprintf("[%s] Cache hash mismatch for %s; re-fitting...", spec$id, basename(mcmc_path)))
  }

  cfg <- spec$cfg
  set.seed(spec$seed_base)
  inits_list <- lapply(seq_len(cfg$n_chains), spec$inits_fn)
  if (is.null(n_cores)) {
    n_cores <- min(cfg$n_chains, parallel::detectCores())
  }

  message(sprintf(
    "[%s] Starting parallel rjags+circmix (%d chains on %d cores: %d adapt + %d burnin + %d x thin %d) at %s",
    spec$id, cfg$n_chains, n_cores, cfg$n_adapt, cfg$n_burnin, cfg$n_samples, cfg$n_thin,
    format(Sys.time(), "%H:%M:%S")
  ))
  t0 <- proc.time()

  run_one_chain <- function(ch) {
    rjags::load.module("circmix", path = circmix_mod_dir, quiet = TRUE)
    rjags::load.module("dic", quiet = TRUE)
    jm <- rjags::jags.model(
      file     = spec$model_file,
      data     = spec$data_jags,
      inits    = inits_list[[ch]],
      n.chains = 1L,
      n.adapt  = cfg$n_adapt,
      quiet    = TRUE
    )
    if (cfg$n_burnin > 0L) {
      update(jm, n.iter = cfg$n_burnin, progress.bar = "none")
    }
    samps <- rjags::coda.samples(
      model          = jm,
      variable.names = spec$monitor_params,
      n.iter         = cfg$n_samples * cfg$n_thin,
      thin           = cfg$n_thin,
      progress.bar   = "none"
    )
    samps[[1L]]
  }

  chain_list <- parallel::mclapply(
    seq_len(cfg$n_chains),
    run_one_chain,
    mc.cores       = n_cores,
    mc.preschedule = FALSE
  )

  bad <- vapply(chain_list, function(x) is.null(x) || inherits(x, "try-error") || !coda::is.mcmc(x), logical(1L))
  if (any(bad)) {
    stop(sprintf("[%s] Parallel chain execution failed on chain(s): %s",
                 spec$id, paste(which(bad), collapse = ", ")))
  }

  mcmc_obj <- coda::as.mcmc.list(chain_list)
  elapsed  <- (proc.time() - t0)[["elapsed"]]
  saveRDS(list(mcmc = mcmc_obj, cache_sig = cache_sig, elapsed_sec = elapsed), mcmc_path)
  message(sprintf("[%s] Finished & cached in %.1f min -> %s (%s)",
                  spec$id, elapsed / 60, basename(mcmc_path), format(Sys.time(), "%H:%M:%S")))
  list(mcmc = mcmc_obj, elapsed_sec = elapsed, from_cache = FALSE)
}

summarize_convergence <- function(mcmc_obj, label, exclude_vars = c("mu[1]", "deviance")) {
  stoch_cols <- setdiff(coda::varnames(mcmc_obj), exclude_vars)
  all_mat <- do.call(rbind, mcmc_obj)
  keep <- stoch_cols[apply(all_mat[, stoch_cols, drop = FALSE], 2, sd) > 1e-12]
  rhats <- coda::gelman.diag(mcmc_obj[, keep], autoburnin = FALSE, multivariate = FALSE)$psrf[, "Point est."]
  ess   <- coda::effectiveSize(mcmc_obj[, keep])
  tibble::tibble(
    Model            = label,
    Chains           = length(mcmc_obj),
    Draws            = nrow(all_mat),
    Max_Rhat         = max(rhats, na.rm = TRUE),
    Worst_Rhat_Param = names(which.max(rhats)),
    Min_ESS          = min(ess, na.rm = TRUE),
    Worst_ESS_Param  = names(which.min(ess))
  )
}

logsumexp2 <- function(a, b) {
  m <- pmax(a, b)
  m + log(exp(a - m) + exp(b - m))
}

# ==============================================================================
# Exact Vectorized R Likelihood Mirror for Both dcircmix (EP) & dcircmix_vp (VP)
# ==============================================================================

# Fixed-precision exact wrapped-Normal + uniform log-density on [0, pi)
eval_draw_ss_ep_logdens <- function(mu_vec, sigma_val, omega_mem, p_guess, y_vec, s_mat) {
  k <- ncol(s_mat)
  n_tr <- length(y_vec)
  w_mem_norm <- omega_mem / sum(omega_mem)

  s_ratio <- sigma_val / pi
  log_terms <- matrix(-Inf, nrow = n_tr, ncol = k)

  if (s_ratio <= 0.4) {
    inv_2sig2 <- 0.5 / (sigma_val * sigma_val)
    log_norm_const <- -0.5 * log(2 * pi) - log(sigma_val)
    for (m in seq_len(k)) {
      d  <- (y_vec - mu_vec[s_mat[, m]]) - pi * round((y_vec - mu_vec[s_mat[, m]]) / pi)
      z0 <- -(d * d) * inv_2sig2
      sm <- rep(1.0, n_tr)
      for (kk in 1:6) {
        kp <- kk * pi
        zp <- -((d + kp)^2) * inv_2sig2 - z0
        zm <- -((d - kp)^2) * inv_2sig2 - z0
        if (max(zp, zm) < -38.0) break
        sm <- sm + ifelse(zp > -38.0, exp(zp), 0.0) + ifelse(zm > -38.0, exp(zm), 0.0)
      }
      log_terms[, m] <- log(max(w_mem_norm[m], .Machine$double.xmin)) + log_norm_const + z0 + log(sm)
    }
  } else {
    alpha <- 2.0 * pi * pi * s_ratio * s_ratio
    for (m in seq_len(k)) {
      d   <- (y_vec - mu_vec[s_mat[, m]]) - pi * round((y_vec - mu_vec[s_mat[, m]]) / pi)
      phi <- 2.0 * d
      sm  <- rep(1.0, n_tr)
      for (n in 1:8) {
        ex <- exp(-alpha * n * n)
        if (ex < 1e-16) break
        sm <- sm + 2.0 * ex * cos(n * phi)
      }
      log_terms[, m] <- log(max(w_mem_norm[m], .Machine$double.xmin)) - log(pi) + log(sm)
    }
  }

  row_max <- log_terms[, 1L]
  if (k > 1L) {
    for (c_i in 2L:k) row_max <- pmax(row_max, log_terms[, c_i])
  }
  log_q   <- row_max + log(rowSums(exp(log_terms - row_max)))
  log_lik <- if (p_guess <= 0) log_q else logsumexp2(log1p(-p_guess) + log_q, log(p_guess) - log(pi))
  list(log_q = log_q, log_lik = log_lik)
}

# Precomputed Chebyshev degree-7 (N = 8) table for vectorized R VP mirror
.WRAPT_CHEB_N <- 8L
.WRAPT_CHEB_THETA <- pi * (0:(.WRAPT_CHEB_N - 1L) + 0.5) / .WRAPT_CHEB_N
.WRAPT_CHEB_UNODES <- 0.5 * sqrt(0.5 * (cos(.WRAPT_CHEB_THETA) + 1.0))
.WRAPT_CHEB_COSMAT <- local({
  mat <- matrix(0.0, .WRAPT_CHEB_N, .WRAPT_CHEB_N)
  for (k in 0:(.WRAPT_CHEB_N - 1L)) {
    w <- (2.0 / .WRAPT_CHEB_N) * cos(k * .WRAPT_CHEB_THETA)
    if (k == 0L) w <- 0.5 * w
    mat[k + 1L, ] <- w
  }
  mat
})

.r_expm1_minus_x <- function(x) {
  if (abs(x) < 1e-3) {
    return(x * x * (0.5 + x * (1 / 6 + x * (1 / 24 + x * (1 / 120 + x / 720)))))
  }
  expm1(x) - x
}

.r_x_minus_log1p <- function(x) {
  if (abs(x) < 1e-3) {
    return(x * x * (0.5 - x * (1 / 3 - x * (0.25 - x * (0.2 - x / 6)))))
  }
  x - log1p(x)
}

.r_log_wrapt_norm_const <- function(s, nu) {
  if (nu > 1e4) {
    al <- 0.5 * nu; inv_a <- 1.0 / al; inv_a2 <- inv_a * inv_a
    return(-0.5 * log(2.0 * pi) - log(s) + inv_a * (-0.125 + inv_a2 * (1 / 192 - inv_a2 / 640)))
  }
  lgamma(0.5 * (nu + 1.0)) - lgamma(0.5 * nu) - 0.5 * log(pi * nu) - log(s)
}

.r_log_wrapt_em_tail <- function(X, a2, inv_a2, s, nu, p, log_norm_unit) {
  X2 <- X * X
  log_g0 <- -p * log1p(X2 * inv_a2)
  inv_r <- 1.0 / (a2 + X2)
  d0 <- 1.0
  d1 <- (-2.0 * p * X) * inv_r
  d2 <- (-2.0 * (p + 1.0) * X * d1 - 1.0 * (2.0 * p) * d0) * inv_r
  d3 <- (-2.0 * (p + 2.0) * X * d2 - 2.0 * (2.0 * p + 1.0) * d1) * inv_r
  d4 <- (-2.0 * (p + 3.0) * X * d3 - 3.0 * (2.0 * p + 2.0) * d2) * inv_r
  d5 <- (-2.0 * (p + 4.0) * X * d4 - 4.0 * (2.0 * p + 3.0) * d3) * inv_r
  d6 <- (-2.0 * (p + 5.0) * X * d5 - 5.0 * (2.0 * p + 4.0) * d4) * inv_r
  d7 <- (-2.0 * (p + 6.0) * X * d6 - 6.0 * (2.0 * p + 5.0) * d5) * inv_r

  c1 <- -d1 / 12.0; c3 <- d3 / 720.0; c5 <- -d5 / 30240.0; c7 <- d7 / 1209600.0
  em_corr <- 0.5 + c1
  if (abs(c3) < 0.5 * abs(c1)) {
    em_corr <- em_corr + c3
    if (abs(c5) < 0.5 * abs(c3)) {
      em_corr <- em_corr + c5
      if (abs(c7) < 0.5 * abs(c5)) em_corr <- em_corr + c7
    }
  }

  ratio <- a2 / X2
  if (ratio < 0.25) {
    coef <- 1.0; s_int <- 1.0 / nu
    for (j in 1:40) {
      coef <- -coef * (p + j - 1.0) / j * ratio
      term <- coef / (nu + 2.0 * j)
      s_int <- s_int + term
      if (abs(term) < 1e-16 * abs(s_int)) break
    }
    I_over_g <- X * exp(p * log1p(ratio)) * s_int
  } else {
    log_I <- pt(-X / s, df = nu, lower.tail = TRUE, log.p = TRUE) - log_norm_unit
    I_over_g <- exp(log_I - log_g0)
  }
  log_g0 + log(I_over_g + em_corr)
}

.r_log_wrapt_delta_ge2 <- function(u, s, nu, a2, inv_a2, p, log_norm_unit) {
  K_cap <- if (nu > 10.0) 16L else 8L
  lref <- -p * log1p((2.0 - abs(u))^2 * inv_a2)
  sm <- 0.0; converged <- FALSE; k_used <- K_cap
  for (k in 2:K_cap) {
    lp <- -p * log1p((k + u)^2 * inv_a2) - lref
    lm <- -p * log1p((k - u)^2 * inv_a2) - lref
    if (lp > -40.0) sm <- sm + exp(lp)
    if (lm > -40.0) sm <- sm + exp(lm)
    ml <- max(lp, lm)
    if (ml < -38.0) {
      x_min <- k + 0.5
      if (log(2.0 * x_min * (1.0 + a2 / (x_min * x_min)) / nu) + ml < -38.0) {
        converged <- TRUE; k_used <- k; break
      }
    }
  }
  if (!converged) {
    ltp <- .r_log_wrapt_em_tail(k_used + 1.0 + u, a2, inv_a2, s, nu, p, log_norm_unit) - lref
    ltm <- .r_log_wrapt_em_tail(k_used + 1.0 - u, a2, inv_a2, s, nu, p, log_norm_unit) - lref
    mx <- max(0.0, ltp, ltm)
    sm_tot <- sm * exp(-mx) +
      (if (ltp - mx > -745.0) exp(ltp - mx) else 0.0) +
      (if (ltm - mx > -745.0) exp(ltm - mx) else 0.0)
    return(lref + mx + log(sm_tot))
  }
  lref + log(sm)
}

.r_wrapt_phi_saddle <- function(c_n, nu) {
  alpha <- 0.5 * nu; ct <- c_n / alpha
  psi2 <- sqrt(1.0 + 4.0 * ct)
  delta_star <- (2.0 * ct) / (1.0 + psi2)
  eu_star <- 1.0 + delta_star; ct_emustar <- ct / eu_star
  neg_alpha_psi_m1 <- -c_n + (c_n * delta_star) / eu_star - alpha * .r_x_minus_log1p(delta_star)
  inv_a <- 1.0 / alpha; inv_a2 <- inv_a * inv_a
  log_pref <- 0.5 * log(alpha / (2.0 * pi)) - inv_a * (1 / 12 - inv_a2 * (1 / 360 - inv_a2 / 1260))
  h <- 0.45 / sqrt(alpha * psi2)
  sm <- 1.0
  for (j in 1:40) {
    v <- j * h
    dp <- -alpha * (eu_star * .r_expm1_minus_x(v) + ct_emustar * .r_expm1_minus_x(-v))
    dm <- -alpha * (eu_star * .r_expm1_minus_x(-v) + ct_emustar * .r_expm1_minus_x(v))
    tp <- if (dp > -40.0) exp(dp) else 0.0
    tm <- if (dm > -40.0) exp(dm) else 0.0
    sm <- sm + tp + tm
    if (tp + tm < 1e-16 * sm) break
  }
  exp(log_pref + neg_alpha_psi_m1) * h * sm
}

# Vectorized exact wrapped Student-t + uniform log-density on [0, pi) matching CircMixMath.h (< 1e-12)
eval_draw_ss_vp_logdens <- function(mu_vec, sigma_val, tau_val, omega_mem, p_guess, y_vec, s_mat) {
  if (tau_val <= 0.0) {
    return(eval_draw_ss_ep_logdens(mu_vec, sigma_val, omega_mem, p_guess, y_vec, s_mat))
  }
  nu <- 2.0 / (sigma_val * sigma_val * tau_val)
  if (!is.finite(nu) || nu > 1e12) {
    return(eval_draw_ss_ep_logdens(mu_vec, sigma_val, omega_mem, p_guess, y_vec, s_mat))
  }

  k <- ncol(s_mat)
  n_tr <- length(y_vec)
  w_mem_norm <- omega_mem / sum(omega_mem)
  s <- sigma_val / pi
  a <- sqrt(nu) * s
  a2 <- a * a

  if (nu < 1e-10 || !(a2 > 0.0)) {
    log_q <- rep(-log(pi), n_tr)
    return(list(log_q = log_q, log_lik = log_q))
  }

  if (s > 0.30 && a > 0.30) {
    # Fourier dual branch: compute phi_n ONCE for all n_tr trials and all k components!
    phi_vec <- numeric(0)
    if (nu <= 100.0) {
      al <- 0.5 * nu
      l2mg <- log(2.0) - lgamma(al)
      for (n in 1:40) {
        z <- 2.0 * pi * n * a
        bk <- besselK(z, al, expon.scaled = TRUE)
        if (!is.finite(bk) || bk <= 0.0) break
        lphi <- l2mg + al * log(0.5 * z) - z + log(bk)
        if (lphi < -37.0) break
        pv <- exp(lphi)
        if (pv < 1e-16) break
        phi_vec <- c(phi_vec, pv)
      }
    } else {
      base_c <- 2.0 * pi * pi * s * s
      for (n in 1:40) {
        pv <- .r_wrapt_phi_saddle(base_c * n * n, nu)
        if (!is.finite(pv) || pv < 1e-16) break
        phi_vec <- c(phi_vec, pv)
      }
    }
    mix_q <- rep(0.0, n_tr)
    for (m in seq_len(k)) {
      d <- (y_vec - mu_vec[s_mat[, m]]) - pi * round((y_vec - mu_vec[s_mat[, m]]) / pi)
      ang <- 2.0 * d
      sm <- rep(1.0, n_tr)
      if (length(phi_vec) > 0L) {
        for (n in seq_along(phi_vec)) {
          sm <- sm + 2.0 * phi_vec[n] * cos(n * ang)
        }
      }
      mix_q <- mix_q + w_mem_norm[m] * pmax(sm, 0.0)
    }
    log_q <- log(pmax(mix_q, .Machine$double.xmin)) - log(pi)
    log_lik <- if (p_guess <= 0) log_q else logsumexp2(log1p(-p_guess) + log_q, log(p_guess) - log(pi))
    return(list(log_q = log_q, log_lik = log_lik))
  }

  # Spatial + Chebyshev degree-7 branch (precompute 8 Chebyshev coeffs ONCE per draw!)
  inv_a2 <- 1.0 / a2
  p <- 0.5 * (nu + 1.0)
  log_norm_unit <- .r_log_wrapt_norm_const(s, nu)
  log_norm_pi   <- log_norm_unit - log(pi)
  ld_max <- .r_log_wrapt_delta_ge2(0.5, s, nu, a2, inv_a2, p, log_norm_unit)

  fv <- vapply(.WRAPT_CHEB_UNODES, function(uv) {
    diff <- .r_log_wrapt_delta_ge2(uv, s, nu, a2, inv_a2, p, log_norm_unit) - ld_max
    if (diff > -745.0) exp(diff) else 0.0
  }, numeric(1L))
  cc <- as.numeric(.WRAPT_CHEB_COSMAT %*% fv)

  log_terms <- matrix(-Inf, nrow = n_tr, ncol = k)
  for (m in seq_len(k)) {
    d  <- (y_vec - mu_vec[s_mat[, m]]) - pi * round((y_vec - mu_vec[s_mat[, m]]) / pi)
    u  <- d / pi
    u2 <- u * u
    au <- abs(u)
    l0  <- -p * log1p(u2 * inv_a2)
    lm1 <- -p * log1p((1.0 - au)^2 * inv_a2)
    lp1 <- -p * log1p((1.0 + au)^2 * inv_a2)

    z <- 8.0 * u2 - 1.0
    two_z <- 2.0 * z
    b1 <- rep(0.0, n_tr)
    b2 <- rep(0.0, n_tr)
    for (cj in .WRAPT_CHEB_N:2L) {
      b0 <- two_z * b1 - b2 + cc[cj]
      b2 <- b1
      b1 <- b0
    }
    rat <- pmax(z * b1 - b2 + cc[1L], 0.0)

    mx <- pmax(l0, lm1, lp1, ld_max)
    sm <- exp(l0 - mx) + exp(lm1 - mx) + exp(lp1 - mx) + rat * exp(ld_max - mx)
    log_terms[, m] <- log(max(w_mem_norm[m], .Machine$double.xmin)) + log_norm_pi + mx + log(sm)
  }

  row_max <- log_terms[, 1L]
  if (k > 1L) {
    for (c_i in 2L:k) row_max <- pmax(row_max, log_terms[, c_i])
  }
  log_q   <- row_max + log(rowSums(exp(log_terms - row_max)))
  log_lik <- if (p_guess <= 0) log_q else logsumexp2(log1p(-p_guess) + log_q, log(p_guess) - log(pi))
  list(log_q = log_q, log_lik = log_lik)
}

extract_thinned_draws <- function(mcmc_obj, n_total_draws) {
  n_ch     <- length(mcmc_obj)
  n_per_ch <- nrow(mcmc_obj[[1]])
  per_ch   <- max(1L, as.integer(floor(n_total_draws / n_ch)))
  idx      <- unique(round(seq(1, n_per_ch, length.out = min(per_ch, n_per_ch))))
  mats     <- lapply(seq_len(n_ch), function(c_i) as.matrix(mcmc_obj[[c_i]][idx, , drop = FALSE]))
  list(
    draws    = do.call(rbind, mats),
    chain_id = rep(seq_len(n_ch), each = length(idx))
  )
}

# Unified pointwise log-likelihood evaluator for ANY of the 8 factorial models
eval_factorial_model_loglik <- function(mcmc_obj, spec, ss_blocks, n_draws = 1000L) {
  th <- extract_thinned_draws(mcmc_obj, n_draws)
  dm <- th$draws
  S  <- nrow(dm)
  mu_cols <- paste0("mu[", seq_len(N_STIMULI), "]")

  ll_list <- vector("list", 6L)
  lq_list <- vector("list", 6L)

  for (k in 1:6) {
    blk  <- ss_blocks[[k]]
    ll_k <- matrix(0.0, nrow = S, ncol = blk$nTrials)
    lq_k <- matrix(0.0, nrow = S, ncol = blk$nTrials)

    sig_nm <- paste0("sigma[", k, "]")
    pg_nm  <- paste0("pGuess[", k, "]")
    om_nms <- if (spec$has_swap && k >= 2L) paste0("omega", k, "[", seq_len(k), "]") else NULL
    s_use  <- if (spec$has_swap) blk$s else blk$s[, 1L, drop = FALSE]

    for (s_i in seq_len(S)) {
      mu_v  <- dm[s_i, mu_cols]
      sig_v <- dm[s_i, sig_nm]
      w_mem <- if (!spec$has_swap || k == 1L) 1.0 else dm[s_i, om_nms]
      pg    <- if (spec$has_guess) dm[s_i, pg_nm] else 0.0
      res   <- if (spec$is_vp) {
        eval_draw_ss_vp_logdens(mu_v, sig_v, dm[s_i, "tau"], w_mem, pg, blk$y, s_use)
      } else {
        eval_draw_ss_ep_logdens(mu_v, sig_v, w_mem, pg, blk$y, s_use)
      }
      ll_k[s_i, ] <- res$log_lik
      lq_k[s_i, ] <- res$log_q
    }
    ll_list[[k]] <- ll_k
    lq_list[[k]] <- lq_k
  }

  list(
    log_lik       = do.call(cbind, ll_list),
    log_q_by_ss   = lq_list,
    log_lik_by_ss = ll_list,
    chain_id      = th$chain_id,
    draws         = dm
  )
}

compute_dic_summary <- function(mcmc_obj, D_at_mean, label) {
  dev_exact <- as.numeric(do.call(rbind, mcmc_obj)[, "deviance"])
  D_bar     <- mean(dev_exact)
  pD_spieg  <- D_bar - D_at_mean
  pD_gelman <- 0.5 * var(dev_exact)
  tibble::tibble(
    Model       = label,
    D_bar       = D_bar,
    D_theta_bar = D_at_mean,
    pD_Spieg    = pD_spieg,
    DIC_Spieg   = D_bar + pD_spieg,
    pD_Gelman   = pD_gelman,
    DIC_Gelman  = D_bar + pD_gelman
  )
}

eval_D_at_posterior_mean_factorial <- function(mcmc_obj, spec, ss_blocks) {
  dm <- do.call(rbind, mcmc_obj)
  mu_bar <- vapply(seq_len(N_STIMULI), function(j) {
    summarize_half_circle(dm[, paste0("mu[", j, "]")], is_anchor = (j == 1L))$mean
  }, numeric(1L))
  tau_bar <- if (spec$is_vp) mean(dm[, "tau"]) else 0.0
  tot_ll <- 0.0
  for (k in 1:6) {
    blk   <- ss_blocks[[k]]
    sig_b <- mean(dm[, paste0("sigma[", k, "]")])
    w_b   <- if (!spec$has_swap || k == 1L) 1.0 else colMeans(dm[, paste0("omega", k, "[", seq_len(k), "]"), drop = FALSE])
    pg_b  <- if (spec$has_guess) mean(dm[, paste0("pGuess[", k, "]")]) else 0.0
    s_use <- if (spec$has_swap) blk$s else blk$s[, 1L, drop = FALSE]
    res   <- if (spec$is_vp) {
      eval_draw_ss_vp_logdens(mu_bar, sig_b, tau_bar, w_b, pg_b, blk$y, s_use)
    } else {
      eval_draw_ss_ep_logdens(mu_bar, sig_b, w_b, pg_b, blk$y, s_use)
    }
    tot_ll <- tot_ll + sum(res$log_lik)
  }
  -2 * tot_ll
}

log_cond_bf_1d_logspace <- function(log_q_vec, beta_b = 2.0) {
  log_inv_pi_q <- -log(pi) - log_q_vec

  h_fn <- function(g) {
    if (g <= 0.0) return(log(beta_b))
    c_val <- log1p(-g)
    r_vec <- log(g) + log_inv_pi_q
    sum(logsumexp2(rep(c_val, length(r_vec)), r_vec)) + log(beta_b) + (beta_b - 1.0) * c_val
  }

  opt <- optimize(h_fn, interval = c(0.0, 1.0 - 1e-12), maximum = TRUE, tol = 1e-10)
  g_star <- opt$maximum
  h_star <- opt$objective
  if (h_fn(0.0) >= h_star) {
    g_star <- 0.0
    h_star <- h_fn(0.0)
  }

  if (g_star > 1e-10) {
    w_vec <- plogis(log(g_star) + log_inv_pi_q - log1p(-g_star))
    d1_t  <- (w_vec - g_star) / (g_star * (1.0 - g_star))
  } else {
    d1_t  <- exp(pmin(log_inv_pi_q, 50)) - 1.0
  }
  neg_h2 <- sum(d1_t * d1_t) + (beta_b - 1.0) / ((1.0 - g_star)^2)
  se_g   <- 1.0 / sqrt(max(neg_h2, 1.0))

  lo   <- max(0.0, g_star - 10.0 * se_g)
  hi   <- min(1.0 - 1e-12, g_star + 10.0 * se_g)
  cuts <- unique(sort(c(0.0, lo, g_star, hi, 1.0 - 1e-12)))

  integrand_vec <- function(gv) {
    vapply(gv, function(g) exp(h_fn(g) - h_star), numeric(1L))
  }

  tot_int <- 0.0
  for (i in seq_len(length(cuts) - 1L)) {
    if (cuts[i + 1L] - cuts[i] > 1e-14) {
      tot_int <- tot_int + integrate(
        integrand_vec, cuts[i], cuts[i + 1L],
        rel.tol = 1e-10, abs.tol = 0, subdivisions = 200L
      )$value
    }
  }
  h_star + log(tot_int)
}

reflected_kde_zero <- function(x) {
  x_ref <- c(x, -x)
  bw_val <- tryCatch(bw.SJ(x_ref), error = function(e) bw.nrd0(x_ref))
  2 * density(x_ref, bw = bw_val, from = 0, to = 0, n = 1)$y
}

summarize_half_circle <- function(vals, ci = c(0.025, 0.975), is_anchor = FALSE) {
  if (is_anchor || sd(vals) < 1e-10) {
    return(list(
      map = 0, mean = 0, median = 0,
      low = 0, high = 0, arc_low = 0, arc_high = 0,
      hpd_low = 0, hpd_high = 0, arc_hpd_low = 0, arc_hpd_high = 0
    ))
  }
  phi  <- (2 * vals) %% (2 * pi)
  phi0 <- atan2(mean(sin(phi)), mean(cos(phi)))
  if (phi0 < 0) phi0 <- phi0 + 2 * pi
  rel        <- Arg(exp(1i * (phi - phi0)))
  rel_bounds <- quantile(rel, probs = ci, names = FALSE)
  rel_med    <- median(rel)
  hpd_b      <- as.numeric(coda::HPDinterval(coda::as.mcmc(rel), prob = ci[2] - ci[1]))
  mu_mean    <- (phi0 / 2) %% pi
  dens       <- density(rel, n = 4096)
  rel_map    <- dens$x[which.max(dens$y)]
  mu_map     <- (mu_mean + rel_map / 2) %% pi
  mu_med     <- (mu_mean + rel_med / 2) %% pi

  list(
    map          = mu_map,
    mean         = mu_mean,
    median       = mu_med,
    low          = (mu_mean + rel_bounds[1] / 2) %% pi,
    high         = (mu_mean + rel_bounds[2] / 2) %% pi,
    arc_low      = mu_mean + rel_bounds[1] / 2,
    arc_high     = mu_mean + rel_bounds[2] / 2,
    hpd_low      = (mu_mean + hpd_b[1] / 2) %% pi,
    hpd_high     = (mu_mean + hpd_b[2] / 2) %% pi,
    arc_hpd_low  = mu_mean + hpd_b[1] / 2,
    arc_hpd_high = mu_mean + hpd_b[2] / 2
  )
}

summarize_mu_geometry <- function(mcmc_obj, label) {
  mu_mat <- do.call(rbind, mcmc_obj)[, paste0("mu[", seq_len(N_STIMULI), "]")]
  purrr::map_dfr(seq_len(N_STIMULI), function(j) {
    res      <- summarize_half_circle(mu_mat[, j], is_anchor = (j == 1L))
    warp     <- atan2(sin(2 * (res$mean   - MU_TRUTH[j])), cos(2 * (res$mean   - MU_TRUTH[j]))) / 2
    warp_map <- atan2(sin(2 * (res$map    - MU_TRUTH[j])), cos(2 * (res$map    - MU_TRUTH[j]))) / 2
    warp_med <- atan2(sin(2 * (res$median - MU_TRUTH[j])), cos(2 * (res$median - MU_TRUTH[j]))) / 2
    map_m_md <- atan2(sin(2 * (res$map    - res$median)),  cos(2 * (res$map    - res$median))) / 2

    if (j == 1L) {
      w_ci  <- c(0.0, 0.0)
      w_hpd <- c(0.0, 0.0)
    } else {
      w_draws <- atan2(sin(2 * (mu_mat[, j] - MU_TRUTH[j])), cos(2 * (mu_mat[, j] - MU_TRUTH[j]))) / 2 * 180 / pi
      w_ci    <- quantile(w_draws, probs = c(0.025, 0.975), names = FALSE)
      w_hpd   <- as.numeric(coda::HPDinterval(coda::as.mcmc(w_draws), prob = 0.95))
    }

    tibble::tibble(
      Model             = label,
      idx               = j,
      physical          = MU_TRUTH[j],
      phys_deg          = MU_TRUTH[j] * 180 / pi,
      map               = res$map,
      mean              = res$mean,
      median            = res$median,
      map_deg           = res$map * 180 / pi,
      mean_deg          = res$mean * 180 / pi,
      median_deg        = res$median * 180 / pi,
      low               = res$low,
      high              = res$high,
      low_deg           = res$low * 180 / pi,
      high_deg          = res$high * 180 / pi,
      arc_low           = res$arc_low,
      arc_high          = res$arc_high,
      hpd_low           = res$hpd_low,
      hpd_high          = res$hpd_high,
      hpd_low_deg       = res$hpd_low * 180 / pi,
      hpd_high_deg      = res$hpd_high * 180 / pi,
      warp_rad          = warp,
      warp_deg          = warp * 180 / pi,
      warp_map_rad      = warp_map,
      warp_map_deg      = warp_map * 180 / pi,
      warp_med_rad      = warp_med,
      warp_med_deg      = warp_med * 180 / pi,
      warp_lo_deg       = w_ci[1],
      warp_hi_deg       = w_ci[2],
      warp_hpd_lo_deg   = w_hpd[1],
      warp_hpd_hi_deg   = w_hpd[2],
      map_minus_med_deg = map_m_md * 180 / pi
    )
  })
}

# Helper: evaluate categorical bias & clustering metrics on a single 72-bin mu vector (in radians on [0, pi))
eval_categorical_metrics_vec <- function(mu_vec, half_window_deg = 15.0) {
  phys_deg <- MU_TRUTH * 180 / pi
  w_raw    <- atan2(sin(2 * (mu_vec - MU_TRUTH)), cos(2 * (mu_vec - MU_TRUTH))) / 2 * 180 / pi
  w_algn   <- aligned_circ_diff_rad(mu_vec, MU_TRUTH) * 180 / pi
  shift    <- atan2(mean(sin(2 * (mu_vec - MU_TRUTH))), mean(cos(2 * (mu_vec - MU_TRUTH)))) / 2 * 180 / pi
  sin4     <- sin(4 * MU_TRUTH)
  a4       <- 2 * mean(w_algn * sin4)
  rms_raw  <- sqrt(mean(w_raw^2))
  rms_algn <- sqrt(mean(w_algn^2))
  # Oblique clustering index C4 in [-1, 1]: 0 = uniform, +1 = all points collapsed at 45/135 deg
  c4_idx   <- -mean(cos(4 * mu_vec))
  # Mean angular distance to nearest oblique category (45 or 135 deg); uniform baseline = 22.5 deg
  mu_deg   <- (mu_vec %% pi) * 180 / pi
  d_45     <- abs(atan2(sin(2 * (mu_vec - pi / 4)),     cos(2 * (mu_vec - pi / 4))) / 2) * 180 / pi
  d_135    <- abs(atan2(sin(2 * (mu_vec - 3 * pi / 4)), cos(2 * (mu_vec - 3 * pi / 4))) / 2) * 180 / pi
  d_obl    <- mean(pmin(d_45, d_135))

  # Local slope d(mu)/d(theta) around oblique centers (45, 135) vs cardinal boundaries (0, 90)
  local_slope_at <- function(centers_rad) {
    slopes <- vapply(centers_rad, function(c0) {
      dx <- atan2(sin(2 * (MU_TRUTH - c0)), cos(2 * (MU_TRUTH - c0))) / 2 * 180 / pi
      keep <- abs(dx) <= half_window_deg
      # Use signed offset of mu relative to center c0 so 0/180 wrap never breaks regression
      dy <- atan2(sin(2 * (mu_vec[keep] - c0)), cos(2 * (mu_vec[keep] - c0))) / 2 * 180 / pi
      xx <- dx[keep]
      sum((xx - mean(xx)) * (dy - mean(dy))) / sum((xx - mean(xx))^2)
    }, numeric(1L))
    mean(slopes)
  }

  sl_obl  <- local_slope_at(c(pi / 4, 3 * pi / 4))
  sl_card <- local_slope_at(c(0.0, pi / 2))

  c(
    a4_sin4_deg       = a4,
    rms_warp_raw_deg  = rms_raw,
    rms_warp_algn_deg = rms_algn,
    mean_shift_deg    = shift,
    cluster_C4        = c4_idx,
    dist_oblique_deg  = d_obl,
    slope_oblique     = sl_obl,
    slope_cardinal    = sl_card,
    slope_ratio       = sl_card / sl_obl
  )
}

# Compute full posterior draw matrix of categorical geometry metrics (for exact trends & contrasts)
compute_categorical_metrics_draws <- function(mcmc_obj, max_draws = 2000L) {
  dm     <- do.call(rbind, mcmc_obj)
  idx    <- unique(round(seq(1, nrow(dm), length.out = min(max_draws, nrow(dm)))))
  mu_mat <- dm[idx, paste0("mu[", seq_len(N_STIMULI), "]"), drop = FALSE]
  res_m  <- t(apply(mu_mat, 1L, eval_categorical_metrics_vec))
  as_tibble(res_m)
}

aligned_circ_diff_rad <- function(mu_a, mu_b) {
  phi_diff <- 2 * (mu_a - mu_b)
  delta    <- atan2(mean(sin(phi_diff)), mean(cos(phi_diff))) / 2
  atan2(sin(2 * (mu_a - mu_b - delta)), cos(2 * (mu_a - mu_b - delta))) / 2
}

aligned_circ_rmsd_deg <- function(mu_a, mu_b) {
  aligned <- aligned_circ_diff_rad(mu_a, mu_b)
  sqrt(mean(aligned^2)) * 180 / pi
}

warp_correlation <- function(mu_a, mu_b) {
  wa <- atan2(sin(2 * (mu_a - MU_TRUTH)), cos(2 * (mu_a - MU_TRUTH))) / 2
  wb <- atan2(sin(2 * (mu_b - MU_TRUTH)), cos(2 * (mu_b - MU_TRUTH))) / 2
  cor(wa, wb)
}

compute_cardinal_sin4_summary <- function(mcmc_obj, label, max_draws = 2000L) {
  dm <- do.call(rbind, mcmc_obj)
  idx <- unique(round(seq(1, nrow(dm), length.out = min(max_draws, nrow(dm)))))
  mu_mat <- dm[idx, paste0("mu[", seq_len(N_STIMULI), "]"), drop = FALSE]
  sin4 <- sin(4 * MU_TRUTH)
  n_d <- nrow(mu_mat)
  a4_vals  <- numeric(n_d)
  rms_vals <- numeric(n_d)
  for (i in seq_len(n_d)) {
    w_deg <- aligned_circ_diff_rad(mu_mat[i, ], MU_TRUTH) * 180 / pi
    a4_vals[i]  <- 2 * mean(w_deg * sin4)
    rms_vals[i] <- sqrt(mean(w_deg^2))
  }
  tibble::tibble(
    Model          = label,
    RMS_Warp_Mean  = mean(rms_vals),
    RMS_Warp_Lo    = quantile(rms_vals, 0.025, names = FALSE),
    RMS_Warp_Hi    = quantile(rms_vals, 0.975, names = FALSE),
    a4_sin4_Mean   = mean(a4_vals),
    a4_sin4_Lo     = quantile(a4_vals, 0.025, names = FALSE),
    a4_sin4_Hi     = quantile(a4_vals, 0.975, names = FALSE)
  )
}
