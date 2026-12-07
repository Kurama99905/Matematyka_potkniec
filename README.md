# Matematyka potknięć: Co Fourier i Shannon mówią o chorobie Parkinsona?

**Autorzy:** Mikołaj Tomczak, Zofia Maj

Repozytorium towarzyszące plakatowi naukowemu w formacie B1 ([poster/plakat_omatko_B1.pdf](poster/plakat_omatko_B1.pdf)). Zawiera pełny kod ekstrakcji cech, walidacji modeli, generowania wykresów oraz kompletne zestawienie wszystkich **9 modeli** i **12 osi nomogramu**.

---

## O projekcie

Analizujemy pionową siłę nacisku stóp (VGRF, 16 czujników we wkładkach, $f_s = 100\,\mathrm{Hz}$, po odrzuceniu pierwszych i ostatnich 2 s chodu) ze zbioru **PhysioNet: Gait in Parkinson's Disease v1.0.0** ($N = 165$ osób: 72 zdrowe kontrole i 93 pacjentów z chorobą Parkinsona w trzech podgrupach `Ga`, `Ju`, `Si`).

Zamiast sprowadzać chód do 6 klasycznych miar biomechanicznych (kadencja, czas wymachu, czas podporu, podwójny podpór, zmienność cyklu CV, asymetria wymachu L/P), traktujemy zapis jako proces stochastyczny i opisujemy go w **3 filarach matematycznych (385 cech DSP)**:

1. **F1 Analiza Fouriera (143 cechy):** gęstość widmowa mocy (estymator Welcha), bilans Parsevala AC/DC, harmoniczne parzyste i nieparzyste, koherencja L/P, roll-off 85%, krótkoczasowe STFT.
2. **F2 Autokorelacja i korelacja wzajemna (95 cech):** powtarzalność po 1 kroku $R(T/2)$ i 2 krokach $R(T)$, czas dekorelacji $\tau_{0.5}/T$, korelacje przetaczania pięta-przód i L/P.
3. **F3 Teoria informacji Shannona (147 cech):** unormowana entropia widmowa $H_{\mathrm{FFT}} \in [0, 1]$, dywergencja Jensena-Shannona (JSD), informacja wzajemna (MI, 16 równych koszyków po standaryzacji na $[-3, 3]$, normowana przez $\sqrt{H_2(X)H_2(Y)}$) oraz entropie czasowe.

Wszystkie modele, skalowania (w tym transformacja Yeo-Johnsona dla biomechaniki) i dobór hiperparametrów były uczone wyłącznie w foldach treningowych dzielonych po pacjencie, bez użycia jakichkolwiek skal klinicznych (UPDRS, Hoehn-Yahr, TUAG).

---

## Pełne zestawienie wszystkich 9 modeli

Walidacja warstwowa po pacjencie ($N = 165$): 5-krotne predykcje poza foldem (OOF), 10x5 powtórzona walidacja krzyżowa (50 foldów) oraz walidacja zagnieżdżona Nested 3x(5x4) CV dla trzech modeli zestawionych na plakacie. Wszystkie 8 modeli DSP osiąga OOF AUC w zakresie **0.909-0.937** wobec **0.825** modelu biomechanicznego.

| Model | OOF AUC | 10x5 CV AUC | Nested CV AUC | Trafność (OOF) | F1 (OOF) | Czułość | Swoistość | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Nomogram (LR L2, 12 bloków DSP)** | **0.932** | 0.929 ± 0.009 | **0.934 ± 0.003** | 84.8% | 0.865 | 86.0% | 83.3% | 0.693 |
| LR L2 pełna przestrzeń (385 cech DSP) | 0.937 | 0.932 ± 0.008 | - | 83.6% | 0.857 | 87.1% | 79.2% | 0.666 |
| SVM liniowy (3 filary DSP) | 0.924 | 0.920 ± 0.011 | - | 84.2% | 0.859 | 84.9% | 83.3% | 0.681 |
| SVM wielomianowy (d=2, 12 poddomen) | 0.919 | 0.924 ± 0.007 | - | 83.0% | 0.853 | 87.1% | 77.8% | 0.654 |
| **SVM RBF (3 filary DSP, nieliniowy)** | **0.917** | 0.916 ± 0.009 | **0.921 ± 0.007** | **86.1%** | **0.876** | **87.1%** | **84.7%** | **0.717** |
| GAM (splajny + LR, 12 poddomen) | 0.912 | 0.915 ± 0.005 | - | 81.8% | 0.842 | 86.0% | 76.4% | 0.629 |
| Naiwny klasyfikator Bayesa (12 poddomen) | 0.909 | 0.913 ± 0.006 | - | 82.4% | 0.845 | 84.9% | 79.2% | 0.642 |
| LR kompaktowy (12 surowych cech DSP) | 0.909 | 0.910 ± 0.012 | - | 81.2% | 0.832 | 82.8% | 79.2% | 0.619 |
| **Biomechanika (LR L2, 6 cech bazowych)** | **0.825** | 0.829 ± 0.009 | **0.832 ± 0.007** | 77.6% | 0.802 | 80.6% | 73.6% | 0.544 |

Przewaga nomogramu nad klasyczną biomechaniką: **+10.7 pkt proc. OOF AUC** (sparowany test DeLonga: $p = 0.002$; 95% CI AUC nomogramu: `0.90-0.97`).

---

## Wszystkie 12 osi nomogramu (385 cech, skalowanie blokowe $1/\sqrt{p_m}$)

Addytywny model regresji logistycznej $L_2$ ($\mathrm{logit}\,P(\mathrm{PD}) = \beta_0 + \sum_{m=1}^{12} \beta_m Z_m$, wyraz wolny $\beta_0 = 0.5136$). Na plakacie pokazano 6 najsilniejszych osi oraz łączny wkład pozostałych 6 bloków. Poniżej pełna tabela wszystkich 12 poddomen uporządkowanych według rozpiętości wkładu do logitu:

| Ranga | Filar | Poddomena (blok) | Liczba cech $p_m$ | Waga $\beta_m$ | Rozpiętość logitu | Maks. punktów |
|---:|---|---|---:|---:|---:|---:|
| 1 | F3 | Dywergencja JSD, informacja wzajemna MI i entropia warunkowa | 34 | +0.8626 | 4.1715 | 100.0 |
| 2 | F1 | Bilans Parsevala (AC/DC) i struktura harmonicznych | 53 | +0.5625 | 3.3415 | 80.1 |
| 3 | F2 | Regularność autokorelacji $R(T/2), R(T)$ i tłumienie | 31 | +0.5046 | 2.7388 | 65.7 |
| 4 | F1 | Widmo mocy PSD, pasma i roll-off 85% | 54 | +0.4480 | 2.2360 | 53.6 |
| 5 | F1 | Koherencja widmowa L/P, faza i symetria bilateralna | 24 | +0.4397 | 2.3215 | 55.7 |
| 6 | F3 | Entropia widmowa Shannona ($H_{\mathrm{FFT}}$, 8 kanałów, podpasma) | 44 | +0.4461 | 2.2351 | 53.6 |
| 7 | F3 | Entropia STFT, przestrzenna, amplitudowa i macierzowa | 30 | +0.3882 | 1.8097 | 43.4 |
| 8 | F3 | Entropie czasowe (SampEn, MSE, FuzzyEn, PermEn) | 39 | +0.3447 | 1.6762 | 40.2 |
| 9 | F2 | Korelacja wzajemna L/P i lokalna stabilność $R(\tau)$ | 17 | +0.3067 | 1.5909 | 38.1 |
| 10 | F2 | Przetaczanie stopy i macierz korelacji 8x8 | 28 | +0.2617 | 1.2312 | 29.5 |
| 11 | F2 | Czas dekorelacji Wienera-Chinczyna $\tau_{0.5}/T$ | 19 | +0.1986 | 1.1448 | 27.4 |
| 12 | F1 | Niestacjonarność krótkoczasowa STFT ($f_0(t)$, Flux, PLV) | 12 | +0.1928 | 1.1665 | 28.0 |

---

## Analiza podgrup i stadiów klinicznych (Nomogram OOF)

### Spójność w 3 podgrupach PhysioNet
| Podgrupa | Zdrowi / PD ($n$) | Nomogram OOF AUC | Biomechanika OOF AUC |
|---|---:|---:|---:|
| `Ga` (Yogev et al., 2005) | 18 / 29 (47) | **0.908** | 0.841 |
| `Ju` (Hausdorff et al., 2007) | 25 / 29 (54) | **0.934** | 0.851 |
| `Si` (Frenkel-Toledo et al., 2005) | 29 / 35 (64) | **0.945** | 0.781 |

### Stadia zaawansowania Hoehn-Yahr (93 pacjentów PD vs 72 kontrole)
| Podgrupa kliniczna | Liczba pacjentów PD | Wykryci (TP) | Pominięci (FN) | Czułość | AUC vs kontrole |
|---|---:|---:|---:|---:|---:|
| Łagodne PD ($\text{Hoehn-Yahr} \le 2.0$) | 55 | 46 | 9 | 83.6% | **0.919** |
| Zaawansowane PD ($\text{Hoehn-Yahr} \ge 2.5$) | 38 | 34 | 4 | 89.5% | **0.951** |

### Analiza eksploracyjna pojedynczych cech (post hoc)
W teście Manna-Whitneya ($p < 10^{-11}$) najsilniejsze pojedyncze cechy 1 czujnika osiągają: `roll-off 85%` (F1, AUC = 0.828), dekorelacja $\tau_{0.5}/T$ (F2, AUC = 0.818) oraz entropia widmowa $H_{\min}$ (F3, AUC = 0.846, CI 0.79-0.91, DeLong vs biomechanika $p = 0.61$). Ze względu na wybór post hoc z 385 cech bez korekty selekcji wynik ten ma wyłącznie charakter eksploracyjny.

---

## Struktura repozytorium

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── 01_extract_features.py       # Ekstrakcja 385 cech DSP oraz 6 cech biomechanicznych
│   ├── 02_train_evaluate.py         # Walidacja 9 modeli (OOF, 10x5 CV, Nested CV, DeLong)
│   └── 03_make_poster_figures.py    # Generowanie 4 wykresów B1 (300 DPI)
├── results/
│   ├── wyniki_modeli_plakat.csv
│   ├── nested_cv_stability.csv
│   ├── statystyki_biomarkerow_plakat.csv
│   └── error_analysis_patients.csv
└── poster/
    ├── plakat_omatko_B1.pdf         # Gotowy plakat B1 (1000 x 707 mm)
    ├── main.tex                     # Źródło LaTeX / TikZ plakatu
    └── img/                         # Wygenerowane wykresy PNG w skali 1:1
```

---

## Odtworzenie wyników

1. Pobierz zbiór danych **Gait in Parkinson's Disease v1.0.0** z PhysioNet (https://physionet.org/content/gaitpdb/1.0.0/) i rozpakuj go do katalogu `data/gait-in-parkinsons-disease-1.0.0/`.
2. Zainstaluj zależności:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Uruchom potok obliczeniowy:

```bash
python3 src/01_extract_features.py
python3 src/02_train_evaluate.py
python3 src/03_make_poster_figures.py
```

4. Opcjonalnie skompiluj plakat B1 z kodu LaTeX (wymagane dwa przebiegi `pdflatex`):

```bash
cd poster
pdflatex main.tex
pdflatex main.tex
```

---

## Bibliografia

1. A. L. Goldberger et al., *PhysioNet: Gait in Parkinson's Disease v1.0.0* (Yogev et al., *Eur. J. Neurosci.* 2005; Hausdorff et al., *Eur. J. Neurosci.* 2007; Frenkel-Toledo et al., *Mov. Disord.* 2005), *Circulation* 2000.
2. P. D. Welch, *The use of fast Fourier transform for the estimation of power spectra*, *IEEE Trans. Audio Electroacoust.* 15(2), 1967.
3. A. Khinchin, *Korrelationstheorie der stationären stochastischen Prozesse*, *Math. Ann.* 109, 1934.
4. C. E. Shannon, *A Mathematical Theory of Communication*, *Bell Syst. Tech. J.* 27, 1948.
5. J. Lin, *Divergence measures based on the Shannon entropy*, *IEEE Trans. Inf. Theory* 37(1), 1991.
6. E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson, *Comparing the areas under two or more correlated receiver operating characteristic curves*, *Biometrics* 44, 1988.
