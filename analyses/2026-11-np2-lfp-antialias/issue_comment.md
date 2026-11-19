**Impact on real data: one NP2.4 hippocampal shank**

KM_012 2024-02-29 `probe01c` (pid `2dc9f15a-1664-4428-b4e0-62dba4e89f69`, 96 channels in CA1/CA2/CA3), 25 s at t=600 s. I streamed the raw AP and re-ran `extract_lfp` with the old filter (N=2, 3 kHz) and the fixed one (N=4, 1 kHz, `fs=fs_ap`). The registered `lf.cbin` matches the old re-extraction to within 0.15%, so every registered NP2 LF file has the bug.

<!-- drag 2026-11-19_np2_lfp_antialias_spectra.png here -->

- **Below 300 Hz the LF is unchanged** (< 0.2 dB). Above 300 Hz the bugged LF sits on a flat aliased floor: +1.1 dB at 500 Hz and +1.5 dB at 700 Hz. Above about 900 Hz most of the gap comes from the new filter's own roll-off (-3 dB at 900 Hz, -6 dB at 1 kHz), not from removing aliases.
- **Fast transients are distorted in the 150-1250 Hz band.** In panel D a sharp event peaks at about 2x its true amplitude in the bugged LF.
- **ephys-atlas LF/CSD/BPR features hardly change.** They are computed after a 0.5-300 Hz band-pass, with bands up to 90 Hz. The median change is 0.001-0.05 across-channel SD, which is 10-100x smaller than the difference between two snippets of the same recording (t=600 s vs t=1200 s). `rms_lf` changes by 0.08% (median) and 1.3% at most.

**Conclusion:** a re-run matters for anyone using the NP2 LF above ~300 Hz (upper ripple band, high-gamma or MUA in the LF). Features computed from it below 300 Hz, including the atlas features, are essentially unaffected.
