/*
============================================================
avaliar.c  -  AVALIAÇÃO LEAVE-ONE-OUT DO PIPELINE
============================================================
Lê rostos/lista_imagens.txt (rostos 100x120 alinhados). Cada foto
vira "teste" contra uma galeria com TODAS as outras fotos (leave-one-out).

Métodos de comparação:
  chi_min : qui-quadrado, menor distância entre as fotos da pessoa
  chi_med : qui-quadrado contra o centróide (média) da pessoa
  dt      : distance transform (artigo, Eq. 6)
  fusao   : chi_min + dt (soma de z-scores)

Métricas: acertos rank-1 e EER (FAR = FRR).

Uso:  ./avaliar [--aug 0|1|2] [--dt] [--luz] [--lista ARQ]
  --aug 1 : galeria também com a foto espelhada
  --aug 2 : espelhada + deslocamentos de +-2 px
  --dt    : avalia também a distance transform (mais lento)
  --luz   : testa com iluminação SIMULADA nas fotos de teste (luz vinda
            da esquerda, direita, de cima, de baixo e ambiente escuro);
            a galeria continua com as fotos originais

Compilar (use os MESMOS -D do resto do projeto):
  gcc -O2 avaliar.c -o avaliar -lm -DLBPH_SEM_JPEG
============================================================
*/
#include "lbph_comum.h"

#define MAX_FOTOS 512
#define MAX_ENTR  4096
#define N_LUZ 5

typedef struct { double eer, limiar; int acertos, total; } Metrica;

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* D[p][g]: distância do teste p à entrada g da galeria
   (ou Dc[p][l], distância ao centróide da pessoa l, se modoCentroide) */
static Metrica avaliarMetrica(double **D, int NP, int G, const int *fotoEntr, const int *pessoaEntr,
                              const int *fotoProbe, const int *pessoaProbe, int L,
                              int modoCentroide, double **Dc) {
    double *gen = (double *)malloc(sizeof(double) * (NP + 1)), *imp = (double *)malloc(sizeof(double) * (size_t)NP * L);
    int ng = 0, ni = 0, acertos = 0;
    for (int p = 0; p < NP; p++) {
        double melhor = 1e300; int melhorL = -1;
        for (int l = 0; l < L; l++) {
            double d = 1e300;
            if (modoCentroide) d = Dc[p][l];
            else
                for (int g = 0; g < G; g++)
                    if (fotoEntr[g] != fotoProbe[p] && pessoaEntr[g] == l && D[p][g] < d) d = D[p][g];
            if (d >= 1e299) continue;
            if (l == pessoaProbe[p]) gen[ng++] = d; else imp[ni++] = d;
            if (d < melhor) { melhor = d; melhorL = l; }
        }
        if (melhorL == pessoaProbe[p]) acertos++;
    }
    Metrica m = {1, 0, acertos, NP};
    qsort(gen, ng, sizeof(double), cmpd);
    qsort(imp, ni, sizeof(double), cmpd);
    double melhorGap = 1e9;
    for (int pass = 0; pass < 2; pass++) {
        double *c = pass ? imp : gen; int nc = pass ? ni : ng;
        for (int i = 0; i < nc; i++) {
            double t = c[i];
            int a = 0, b = 0;
            while (a < ng && gen[a] <= t) a++;
            while (b < ni && imp[b] <= t) b++;
            double frr = 1.0 - (double)a / ng, far = (double)b / ni;
            if (fabs(far - frr) < melhorGap) { melhorGap = fabs(far - frr); m.eer = (far + frr) / 2; m.limiar = t; }
        }
    }
    free(gen); free(imp);
    return m;
}

/* Iluminação simulada: rampa de sombreamento (1.0 -> 0.2) + ruído + quantização 8 bits.
   modo 0: luz da esquerda | 1: direita | 2: de cima | 3: de baixo | 4: ambiente escuro (x0.25) */
static void aplicarLuz(const uint8_t *src, uint8_t *dst, int modo, unsigned semente) {
    unsigned s = semente * 2654435761u + 12345u;
    for (int y = 0; y < ALTURA_ALVO; y++)
        for (int x = 0; x < LARGURA_ALVO; x++) {
            double ganho;
            switch (modo) {
                case 0: ganho = 1.0 - 0.8 * x / (LARGURA_ALVO - 1); break;
                case 1: ganho = 0.2 + 0.8 * x / (LARGURA_ALVO - 1); break;
                case 2: ganho = 1.0 - 0.8 * y / (ALTURA_ALVO - 1); break;
                case 3: ganho = 0.2 + 0.8 * y / (ALTURA_ALVO - 1); break;
                default: ganho = 0.25; break;
            }
            s = s * 1664525u + 1013904223u;
            double ruido = ((s >> 8) & 0xFFFF) / 65535.0 * 3.0 - 1.5;      /* +-1.5 níveis */
            double v = src[y * LARGURA_ALVO + x] * ganho + ruido;
            dst[y * LARGURA_ALVO + x] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v + 0.5));
        }
}

int main(int argc, char **argv) {
    const char *lista = "rostos/lista_imagens.txt";
    int aug = 0, usarDT = 0, luz = 0, verbose = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--aug") && i + 1 < argc) aug = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dt")) usarDT = 1;
        else if (!strcmp(argv[i], "--luz")) luz = 1;
        else if (!strcmp(argv[i], "--lista") && i + 1 < argc) lista = argv[++i];
        else if (!strcmp(argv[i], "-v")) verbose = 1;
    }
    inicializarLBPH();

    /* ---- fotos ---- */
    static uint8_t *foto[MAX_FOTOS];
    static int pessoaFoto[MAX_FOTOS];
    static char nomes[MAX_FOTOS][128];
    int L = 0, P = 0;
    FILE *f = fopen(lista, "r");
    if (!f) { printf("Nao achei %s (rode na pasta do projeto)\n", lista); return 1; }
    char linha[512];
    while (fgets(linha, sizeof linha, f) && P < MAX_FOTOS) {
        linha[strcspn(linha, "\r\n")] = 0;
        if (strlen(linha) < 4) continue;
        int w, h;
        uint8_t *im = lerImagemCinza(linha, &w, &h);
        if (!im) continue;
        if (w != LARGURA_ALVO || h != ALTURA_ALVO) { uint8_t *r = redimensionarBilinear(im, w, h, LARGURA_ALVO, ALTURA_ALVO); free(im); im = r; }
        foto[P] = im;
        char rot[128]; extrair_rotulo(linha, rot, sizeof rot);
        int k = -1;
        for (int j = 0; j < L; j++) if (!strcmp(nomes[j], rot)) { k = j; break; }
        if (k < 0) { k = L++; snprintf(nomes[k], 128, "%s", rot); }
        pessoaFoto[P++] = k;
    }
    fclose(f);

    /* ---- galeria: foto original + variantes de aumento ---- */
    static int fotoEntr[MAX_ENTR], pessoaEntr[MAX_ENTR];
    static uint8_t *entrImg[MAX_ENTR];
    int G = 0;
    for (int p = 0; p < P; p++) {
        entrImg[G] = (uint8_t *)malloc(NPIX); memcpy(entrImg[G], foto[p], NPIX);
        fotoEntr[G] = p; pessoaEntr[G++] = pessoaFoto[p];
        if (aug >= 1) {
            entrImg[G] = (uint8_t *)malloc(NPIX); espelharH(foto[p], entrImg[G]);
            fotoEntr[G] = p; pessoaEntr[G++] = pessoaFoto[p];
        }
        if (aug >= 2) {
            static const int sh[4][2] = {{2, 0}, {-2, 0}, {0, 2}, {0, -2}};
            for (int s = 0; s < 4; s++) {
                entrImg[G] = (uint8_t *)malloc(NPIX); deslocarImg(foto[p], entrImg[G], sh[s][0], sh[s][1]);
                fotoEntr[G] = p; pessoaEntr[G++] = pessoaFoto[p];
            }
        }
    }

    /* ---- testes (probes): originais ou com iluminação simulada ---- */
    int NP = luz ? P * N_LUZ : P;
    uint8_t **csP = (uint8_t **)malloc(NP * sizeof(uint8_t *)), **ciP = (uint8_t **)malloc(NP * sizeof(uint8_t *));
    int *fotoProbe = (int *)malloc(NP * sizeof(int)), *pessoaProbe = (int *)malloc(NP * sizeof(int));
    double **vecP = (double **)malloc(NP * sizeof(double *));
    for (int i = 0; i < NP; i++) {
        int p = luz ? i / N_LUZ : i;
        uint8_t img[NPIX];
        if (luz) aplicarLuz(foto[p], img, i % N_LUZ, (unsigned)i); else memcpy(img, foto[p], NPIX);
        csP[i] = (uint8_t *)malloc(NPIX); ciP[i] = (uint8_t *)malloc(NPIX);
        rostoParaCodigos(img, csP[i], ciP[i]);
        vecP[i] = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
        histogramasLBPH(csP[i], ciP[i], vecP[i]);
        fotoProbe[i] = p; pessoaProbe[i] = pessoaFoto[p];
    }

    /* ---- descritores da galeria ---- */
    double **vecE = (double **)malloc(G * sizeof(double *));
    for (int g = 0; g < G; g++) {
        uint8_t *cs = (uint8_t *)malloc(NPIX), *ci = (uint8_t *)malloc(NPIX);
        rostoParaCodigos(entrImg[g], cs, ci);
        vecE[g] = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
        histogramasLBPH(cs, ci, vecE[g]);
        free(cs); free(ci);
    }

    /* ---- matrizes de distância ---- */
    double **Dchi = (double **)malloc(NP * sizeof(double *)), **Ddt = (double **)malloc(NP * sizeof(double *));
    double **Dcen = (double **)malloc(NP * sizeof(double *));
    for (int i = 0; i < NP; i++) {
        Dchi[i] = (double *)malloc(G * sizeof(double)); Ddt[i] = (double *)calloc(G, sizeof(double));
        Dcen[i] = (double *)malloc(L * sizeof(double));
        for (int g = 0; g < G; g++) Dchi[i][g] = chi2(vecP[i], vecE[g], TAMANHO_VETOR_LBPH);
    }
    /* centróide por pessoa (só fotos ORIGINAIS da galeria, sem a foto de teste) */
    double *c = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    for (int i = 0; i < NP; i++)
        for (int l = 0; l < L; l++) {
            int n = 0; memset(c, 0, TAMANHO_VETOR_LBPH * sizeof(double));
            for (int g = 0; g < G; g++) {
                int original = (g == 0) || (fotoEntr[g] != fotoEntr[g - 1]);   /* 1ª entrada de cada foto */
                if (original && pessoaEntr[g] == l && fotoEntr[g] != fotoProbe[i]) {
                    n++; for (int j = 0; j < TAMANHO_VETOR_LBPH; j++) c[j] += vecE[g][j];
                }
            }
            if (!n) { Dcen[i][l] = 1e300; continue; }
            for (int j = 0; j < TAMANHO_VETOR_LBPH; j++) c[j] /= n;
            Dcen[i][l] = chi2(vecP[i], c, TAMANHO_VETOR_LBPH);
        }
    if (usarDT) {
        for (int g = 0; g < G; g++) {
            uint8_t *cs = (uint8_t *)malloc(NPIX), *ci = (uint8_t *)malloc(NPIX);
            rostoParaCodigos(entrImg[g], cs, ci);
            uint8_t *mapa = construirDT(cs, ci);
            for (int i = 0; i < NP; i++) Ddt[i][g] = distanciaDT(mapa, csP[i], ciP[i]);
            free(mapa); free(cs); free(ci);
        }
    }

    Metrica mA = avaliarMetrica(Dchi, NP, G, fotoEntr, pessoaEntr, fotoProbe, pessoaProbe, L, 0, NULL);
    Metrica mB = avaliarMetrica(NULL, NP, G, fotoEntr, pessoaEntr, fotoProbe, pessoaProbe, L, 1, Dcen);
    printf("%s TT=%d MASC=%d LTP=%d t=%.2f grid=%dx%d aug=%d | ", luz ? "[LUZ]" : "[orig]", USAR_TT, USAR_MASCARA, USAR_LTP,
           (double)LTP_T, GRID_X, GRID_Y, aug);
    printf("chi_min %3d/%d EER %4.1f%% | chi_med %3d/%d EER %4.1f%%", mA.acertos, NP, mA.eer * 100, mB.acertos, NP, mB.eer * 100);
    if (usarDT) {
        Metrica mC = avaliarMetrica(Ddt, NP, G, fotoEntr, pessoaEntr, fotoProbe, pessoaProbe, L, 0, NULL);
        double ma = 0, sa = 0, mb = 0, sb = 0; long n = 0;
        for (int i = 0; i < NP; i++) for (int g = 0; g < G; g++) if (fotoEntr[g] != fotoProbe[i]) { ma += Dchi[i][g]; mb += Ddt[i][g]; n++; }
        ma /= n; mb /= n;
        for (int i = 0; i < NP; i++) for (int g = 0; g < G; g++) if (fotoEntr[g] != fotoProbe[i]) { sa += (Dchi[i][g] - ma) * (Dchi[i][g] - ma); sb += (Ddt[i][g] - mb) * (Ddt[i][g] - mb); }
        sa = sqrt(sa / n); sb = sqrt(sb / n);
        double **Df = (double **)malloc(NP * sizeof(double *));
        for (int i = 0; i < NP; i++) { Df[i] = (double *)malloc(G * sizeof(double)); for (int g = 0; g < G; g++) Df[i][g] = (Dchi[i][g] - ma) / sa + (Ddt[i][g] - mb) / sb; }
        Metrica mD = avaliarMetrica(Df, NP, G, fotoEntr, pessoaEntr, fotoProbe, pessoaProbe, L, 0, NULL);
        printf(" | dt %3d/%d EER %4.1f%% | fusao %3d/%d EER %4.1f%%", mC.acertos, NP, mC.eer * 100, mD.acertos, NP, mD.eer * 100);
    }
    printf("\n");
    if (verbose) printf("(%d fotos, %d pessoas, %d entradas na galeria, %d testes)\n", P, L, G, NP);
    return 0;
}