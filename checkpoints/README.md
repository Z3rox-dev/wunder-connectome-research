# Checkpoint (PyTorch `.pt`) delle reti dei pacchetti finali

Pesi a piena precisione delle reti che compongono i pacchetti in `../packages/`, piu' le basi da cui sono state specializzate. I pacchetti contengono le stesse reti gia' convertite (fp16 / int8) dai costruttori `cx/agy_exp/build_wlob5_sub.py` e `cx/agy_exp/repack_fast_wlob5_v*.py`. Controllo: `md5sum -c MD5SUMS.txt`.

## Record `RT174f` (0,67421)
| Regime | Rete (peso nel regime) | File |
|---|---|---|
| r0, lato A | minGRU `MA15CT4F_s96` (,65) + `MA25CT4F_s197` (,35) | `main_runs/` |
| r0, partner a cancello d'eta' | WL5 `PW5CT4F_s96_r0` (qmix `[0,85, 0, 0, 100]`, w15 ,35) | `r1_final_specialists/` |
| r1 | ,5 `PW5CT4MF_s96_r1` + ,5 `PW5CT6F_s300` (w15 0) | `r1_final_specialists/`, `r1_agyF_bases/` |
| r2 | `PW5CT4MF_s96_r2` (w15 ,15) | `r1_final_specialists/` |
| r3, lato B | ,45 `PW5CT6F_s96_r3b` + ,55 `PW5GCT4F_s197_r3b` (w15 ,68) | `r1_final_specialists/` |

Comando di costruzione (r1): `R0P=runs_x/PW5CT4F_s96_r0 Y0=0.35 R1M=runs_x/PW5CT4MF_s96_r1 R1U=audit_wl5/agyF/PW5CT6F_s300 R2N=runs_x/PW5CT4MF_s96_r2 Y2=0.15 R3A=runs_x/PW5CT6F_s96_r3b R3B=runs_x/PW5GCT4F_s197_r3b W3A=0.45 W3B=0.55 Y3=0.68 ./fx_build191.sh NOME` (script in `r1_machine/cx/`), poi `claude_tools/fx_repack_v2.py` (kernel v2).

## Candidati del 15-11
- `RT208f` / `RT209f`: le stesse reti dopo un ultimo passo solo-valid, file `*F2.pt` (`r1_final_specialists/`); `RT209f` aggiunge la lettura di r3 per stato (`claude_tools/pr/`).
- `RT221f`: r3 a due rami: "tipo valid" = `PW5CT6F_s96_r3bF2` + `PW5GCT4F_s197_r3bF2`, "tipo train" = `PW5CT6F_s96_r3bF2` + `PW5GCT4_s197_r3x2`. La rete di riserva va costruita con peso 0.000001, non 0 (vedi `cx/LIBRO_NERO.md`, voce 11-15 18:20 UTC).
- `RT199f`: record + lettura di r3 per stato.
- `RT125v6`, ramo "tipo train" di r3: `PROD_SPC6_hz_r3_soup3` + `PROD_SPG6_hz_r3_soup3` (`gen2_prod_soups/`).

## Catena di addestramento
basi WL5 prima del passo F (`PW5CT4_s96`, `PW5CT6_s96`, `PW5GCT4_s197`, ...) → passo F con valid (`PW5CT4F_s96`, `PW5CT6F_s96`, `PW5GCT4F_s197`, ...: `wl5_bases_archive/`, `r1_agyF_bases/`, `r1_audit_bases/`) → specializzate per regime (`*_r0`, `*_r1`, `*_r2`, `*_r3b`: `r1_final_specialists/`). minGRU di r0: `MA*CT4_*` (base) → `MA*CT4F_*` (passo F). Gli studenti `STW5*` sono le basi distillate. Ricette e comandi: registri in `cx/logs/`, `r1_machine/cx/logs/`, `cx/runs_logs/`, script `cx/agy_exp/train_wlob5*.py`, `r1_machine/cx/fx_pspec*.sh`; semi nei nomi (`_s96`, `_s197`, `_s300`).

## Cosa manca
- Reti di generazione 7 (`PROD7_*`, usate in `RT122v6` / `RT125v6`): la seconda sessione le ha cancellate dopo la costruzione dei pacchetti; restano solo, quantizzate, dentro i pacchetti. Ricette in `other_session_shm/agy_day/prod2*_main*.sh` e nei registri `other_session_shm/agy_day/logs/PROD7_*.log`.
- Previsioni dei maestri (`train_tch*.npy`, ~850 MB l'una) e dati: si rigenerano con gli script a partire dai dati della gara.
