# GIST: Grouped Index Semantic Transmission with Structured Index-Prior Correction

Current baseline runners for the paper comparison.

- `_paths.py`: shared workspace-relative paths and dense SNR list.
- `runners/paper_jpeg_ldpc_dense_eval.py`: BPG+LDPC.
- `runners/paper_learned_ldpc_bpp1_eval.py`: MBT2018-VBR+LDPC.
- `runners/paper_hpcm_ldpc_bpp_eval.py`: HPCM-Large+LDPC.
- `runners/paper_witt_dense_eval.py`: WITT.
- `runners/sgdjscc_remote_kodak_eval.py`: SGDJSCC.
- `runners/paper_jcm_vae_official_eval.py`: JCM-VAE loader and patch utilities.
- `runners/paper_jcm_vae_official_0p25_ber_channel_eval.py`: JCM-VAE 0.25 bpp BER-channel evaluation.
