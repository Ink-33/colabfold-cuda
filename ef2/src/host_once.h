#pragma once
// Split-host-driver macros for cf-ef2:
//   trunk_driver_tu.cu (LF_EF2_TRUNK_HOST=1): owns trunk.cuh & pair90.cuh host bodies (LF_ONCE_EF2T / LF_BODY_EF2T)
//   heads_driver_tu.cu (LF_EF2_HEADS_HOST=1): owns atoms.cuh, msa.cuh, diffusion.cuh, sampler.cuh, confidence.cuh host bodies (LF_ONCE_EF2H / LF_BODY_EF2H)
//   ef2.cu (LF_KSHARD==0): sees declarations only for both; compiles main, esmc, rescore, mgtrunk.
//   kshard1..8_tu.cu (LF_KSHARD_EXPLICIT=1): LF_BODY_EF2T=0, LF_BODY_EF2H=0 (non-inline declarations only).
//   Standalone consumers / unit tests (no LF_EF2_MAIN_TU): plain inline, both bodies = 1.
#if defined(LF_EF2_MAIN_TU) && defined(LF_KSHARD) && (LF_KSHARD == 0 || (defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT) || (defined(LF_EF2_TRUNK_HOST) && LF_EF2_TRUNK_HOST) || (defined(LF_EF2_HEADS_HOST) && LF_EF2_HEADS_HOST))
#define LF_ONCE_EF2T
#define LF_ONCE_EF2H
#else
#define LF_ONCE_EF2T inline
#define LF_ONCE_EF2H inline
#endif
#ifndef LF_BODY_EF2T
#if defined(LF_EF2_MAIN_TU) && defined(LF_KSHARD) && (LF_KSHARD == 0 || (defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT) || (defined(LF_EF2_HEADS_HOST) && LF_EF2_HEADS_HOST)) && !(defined(LF_EF2_TRUNK_HOST) && LF_EF2_TRUNK_HOST)
#define LF_BODY_EF2T 0
#else
#define LF_BODY_EF2T 1
#endif
#endif
#ifndef LF_BODY_EF2H
#if defined(LF_EF2_MAIN_TU) && defined(LF_KSHARD) && (LF_KSHARD == 0 || (defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT) || (defined(LF_EF2_TRUNK_HOST) && LF_EF2_TRUNK_HOST)) && !(defined(LF_EF2_HEADS_HOST) && LF_EF2_HEADS_HOST)
#define LF_BODY_EF2H 0
#else
#define LF_BODY_EF2H 1
#endif
#endif
