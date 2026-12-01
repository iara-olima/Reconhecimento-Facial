/*
============================================================
lbph_comum.h  -  PIPELINE COMPARTILHADO (treino, teste, câmera)
============================================================
Fonte única do descritor. lbph_n.c, kmeans_n.c, reconhecimento_n.c,
avaliar.c e camera.cpp incluem ESTE arquivo, então treino e teste
nunca divergem.

Pipeline (baseado em Tan & Triggs, IEEE TIP 2010):
  rosto 100x120 (alinhado) -> Gamma -> DoG -> MÁSCARA elíptica
  -> equalização de contraste (média só dentro da máscara) -> tanh
  -> LTP 3x3 uniforme (padrões superior/inferior, 59 bins cada)
  -> histogramas por célula (só pixels válidos) normalizados L1
  -> distância qui-quadrado  e/ou  distance transform (DT)

Tudo pode ser alterado na compilação com -D, por exemplo:
  gcc -DUSAR_LTP=0 -DGRID_X=5 -DGRID_Y=6 ...
(Compile TODOS os programas com os MESMOS -D.)
============================================================
*/
#ifndef LBPH_COMUM_H
#define LBPH_COMUM_H

#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <math.h>

#if !defined(LBPH_SEM_LEITORES) && !defined(LBPH_SEM_JPEG)
#include <jpeglib.h>
#endif

/* ===================== PARÂMETROS ===================== */
#define LARGURA_ALVO 100
#define ALTURA_ALVO  120
#define NPIX (LARGURA_ALVO * ALTURA_ALVO)

#ifndef USAR_TT
#define USAR_TT 1          /* 1 = cadeia Tan&Triggs; 0 = só equalização de histograma (antigo) */
#endif
#ifndef USAR_MASCARA
#define USAR_MASCARA 1     /* 1 = máscara elíptica do rosto (tira cabelo/fundo/ombros) */
#endif
#ifndef USAR_LTP
#define USAR_LTP 1         /* 1 = LTP (2 canais); 0 = LBP clássico (1 canal) */
#endif
#ifndef LTP_T
#define LTP_T 0.10f        /* limiar do LTP (na escala da saída do TT) */
#endif
#ifndef GRID_X
#define GRID_X 10          /* células ~10x10 px (o artigo usa 8x8 em 128x128) */
#endif
#ifndef GRID_Y
#define GRID_Y 12
#endif

/* Cadeia de pré-processamento (valores padrão do artigo, Tabela I) */
#ifndef TT_GAMMA
#define TT_GAMMA  0.2f
#endif
#ifndef TT_SIGMA0
#define TT_SIGMA0 1.5f
#endif
#ifndef TT_SIGMA1
#define TT_SIGMA1 3.0f
#endif
#ifndef TT_A
#define TT_A      0.1f
#endif
#ifndef TT_TAU
#define TT_TAU    10.0f
#endif

/* Máscara elíptica (centro e semi-eixos em pixels do recorte 100x120) */
#ifndef MASC_CX
#define MASC_CX 50.0f
#endif
#ifndef MASC_CY
#define MASC_CY 62.0f
#endif
#ifndef MASC_RX
#define MASC_RX 39.0f
#endif
#ifndef MASC_RY
#define MASC_RY 50.0f
#endif

/* Distance transform: penalidade truncada min(d, DT_TAU) (artigo: 6 px) */
#ifndef DT_TAU
#define DT_TAU 6.0f
#endif

#define BINS_UNIF 59                         /* 58 uniformes + 1 "outros" */
#if USAR_LTP
#define NUM_CANAIS 2
#else
#define NUM_CANAIS 1
#endif
#define BINS_LBP   (BINS_UNIF * NUM_CANAIS)  /* bins por célula */
#define NUM_BLOCOS (GRID_X * GRID_Y)
#define NUM_HIST   (NUM_BLOCOS * NUM_CANAIS) /* histogramas de 59 bins */
#define TAMANHO_VETOR_LBPH (NUM_BLOCOS * BINS_LBP)
#define COD_INVALIDO 255

/* ===================== ESTADO GLOBAL ===================== */
static int     g_tabelaUniforme[256];
static uint8_t g_mascara[NPIX];   /* 1 = dentro da elipse */
static uint8_t g_valido[NPIX];    /* 1 = pixel cujo 3x3 inteiro está na máscara */
static int     g_nMascara = 0;
static int     g_nValidos = 0;

static void inicializarLBPH(void) {
    int proximo = 0;
    for (int c = 0; c < 256; c++) {
        int transicoes = 0;
        for (int i = 0; i < 8; i++) {
            int b1 = (c >> i) & 1, b2 = (c >> ((i + 1) % 8)) & 1;
            if (b1 != b2) transicoes++;
        }
        g_tabelaUniforme[c] = (transicoes <= 2) ? proximo++ : -1;
    }
    for (int c = 0; c < 256; c++)
        if (g_tabelaUniforme[c] < 0) g_tabelaUniforme[c] = BINS_UNIF - 1;

    g_nMascara = 0;
    for (int y = 0; y < ALTURA_ALVO; y++)
        for (int x = 0; x < LARGURA_ALVO; x++) {
            float dx = (x - MASC_CX) / MASC_RX, dy = (y - MASC_CY) / MASC_RY;
            int dentro = USAR_MASCARA ? (dx * dx + dy * dy <= 1.0f) : 1;
            g_mascara[y * LARGURA_ALVO + x] = (uint8_t)dentro;
            g_nMascara += dentro;
        }
    g_nValidos = 0;
    for (int y = 0; y < ALTURA_ALVO; y++)
        for (int x = 0; x < LARGURA_ALVO; x++) {
            int ok = (x >= 1 && x < LARGURA_ALVO - 1 && y >= 1 && y < ALTURA_ALVO - 1);
            for (int j = -1; ok && j <= 1; j++)
                for (int i = -1; i <= 1; i++)
                    if (!g_mascara[(y + j) * LARGURA_ALVO + (x + i)]) { ok = 0; break; }
            g_valido[y * LARGURA_ALVO + x] = (uint8_t)ok;
            g_nValidos += ok;
        }
}
#define inicializarTabelaUniforme inicializarLBPH   /* nome antigo */

/* ===================== REDIMENSIONAR / ESPELHAR / DESLOCAR ===================== */
static uint8_t *redimensionarBilinear(const uint8_t *src, int sw, int sh, int dw, int dh) {
    uint8_t *dst = (uint8_t *)malloc((size_t)dw * dh);
    if (!dst) return NULL;
    for (int y = 0; y < dh; y++) {
        double sy = (y + 0.5) * sh / dh - 0.5;
        if (sy < 0) sy = 0;
        if (sy > sh - 1) sy = sh - 1;
        int y0 = (int)sy, y1 = (y0 + 1 < sh) ? y0 + 1 : y0;
        double fy = sy - y0;
        for (int x = 0; x < dw; x++) {
            double sx = (x + 0.5) * sw / dw - 0.5;
            if (sx < 0) sx = 0;
            if (sx > sw - 1) sx = sw - 1;
            int x0 = (int)sx, x1 = (x0 + 1 < sw) ? x0 + 1 : x0;
            double fx = sx - x0;
            double v = src[y0 * sw + x0] * (1 - fx) * (1 - fy) + src[y0 * sw + x1] * fx * (1 - fy)
                     + src[y1 * sw + x0] * (1 - fx) * fy       + src[y1 * sw + x1] * fx * fy;
            dst[y * dw + x] = (uint8_t)(v + 0.5);
        }
    }
    return dst;
}

/* Imagens 100x120 -> 100x120 (para aumento de dados da galeria) */
static void espelharH(const uint8_t *src, uint8_t *dst) {
    for (int y = 0; y < ALTURA_ALVO; y++)
        for (int x = 0; x < LARGURA_ALVO; x++)
            dst[y * LARGURA_ALVO + x] = src[y * LARGURA_ALVO + (LARGURA_ALVO - 1 - x)];
}
static void deslocarImg(const uint8_t *src, uint8_t *dst, int dx, int dy) {
    for (int y = 0; y < ALTURA_ALVO; y++)
        for (int x = 0; x < LARGURA_ALVO; x++) {
            int sx = x - dx, sy = y - dy;
            sx = sx < 0 ? 0 : (sx >= LARGURA_ALVO ? LARGURA_ALVO - 1 : sx);
            sy = sy < 0 ? 0 : (sy >= ALTURA_ALVO ? ALTURA_ALVO - 1 : sy);
            dst[y * LARGURA_ALVO + x] = src[sy * LARGURA_ALVO + sx];
        }
}

/* ===================== NORMALIZAÇÃO DE ILUMINAÇÃO ===================== */
static int clampi_(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Gaussiana separável, borda "estender constante" (recomendada no artigo) */
static void gaussSeparavel(const float *src, float *dst, int w, int h, float sigma) {
    int r = (int)ceilf(3.0f * sigma), n = 2 * r + 1;
    float *k = (float *)malloc(n * sizeof(float));
    float *tmp = (float *)malloc((size_t)w * h * sizeof(float));
    float soma = 0;
    for (int i = -r; i <= r; i++) { k[i + r] = expf(-(float)(i * i) / (2.0f * sigma * sigma)); soma += k[i + r]; }
    for (int i = 0; i < n; i++) k[i] /= soma;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float s = 0;
            for (int i = -r; i <= r; i++) s += k[i + r] * src[y * w + clampi_(x + i, 0, w - 1)];
            tmp[y * w + x] = s;
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float s = 0;
            for (int i = -r; i <= r; i++) s += k[i + r] * tmp[clampi_(y + i, 0, h - 1) * w + x];
            dst[y * w + x] = s;
        }
    free(k); free(tmp);
}

static void equalizarHistograma(uint8_t *img, int n) {
    int hist[256] = {0};
    for (int i = 0; i < n; i++) hist[img[i]]++;
    int cdf[256], acc = 0, cdfMin = 0;
    for (int i = 0; i < 256; i++) {
        acc += hist[i]; cdf[i] = acc;
        if (cdfMin == 0 && acc > 0) cdfMin = acc;
    }
    if (n == cdfMin) return;
    uint8_t mapa[256];
    for (int i = 0; i < 256; i++) {
        int v = (int)((double)(cdf[i] - cdfMin) / (n - cdfMin) * 255.0 + 0.5);
        mapa[i] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    for (int i = 0; i < n; i++) img[i] = mapa[img[i]];
}

/*
Entrada : rosto 100x120 uint8.   Saída: imagem float 100x120.
  USAR_TT = 1 : Gamma -> DoG -> máscara -> equalização de contraste -> tanh
  USAR_TT = 0 : equalização de histograma (comportamento antigo)
A máscara entra DEPOIS do DoG e ANTES da equalização de contraste, como
recomenda o artigo: a média de contraste só considera pixels do rosto.
Fora da máscara a saída é 0.
*/
static void normalizarIluminacao(const uint8_t *img, float *saida) {
    const int n = NPIX;
    if (!USAR_TT) {
        uint8_t *tmp = (uint8_t *)malloc(n);
        memcpy(tmp, img, n);
        equalizarHistograma(tmp, n);
        for (int i = 0; i < n; i++) saida[i] = g_mascara[i] ? (float)tmp[i] : 0.0f;
        free(tmp);
        return;
    }
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = powf(i / 255.0f, TT_GAMMA);

    float *g  = (float *)malloc(n * sizeof(float));
    float *b0 = (float *)malloc(n * sizeof(float));
    float *b1 = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) g[i] = lut[img[i]];
    gaussSeparavel(g, b0, LARGURA_ALVO, ALTURA_ALVO, TT_SIGMA0);
    gaussSeparavel(g, b1, LARGURA_ALVO, ALTURA_ALVO, TT_SIGMA1);
    for (int i = 0; i < n; i++) saida[i] = g_mascara[i] ? (b0[i] - b1[i]) : 0.0f;
    free(g); free(b0); free(b1);

    int nm = g_nMascara > 0 ? g_nMascara : 1;
    /* fase 1 */
    double m = 0;
    for (int i = 0; i < n; i++) if (g_mascara[i]) m += pow(fabs((double)saida[i]), TT_A);
    double esc = pow(m / nm, 1.0 / TT_A);
    if (esc > 1e-12) for (int i = 0; i < n; i++) saida[i] = (float)(saida[i] / esc);
    /* fase 2 */
    m = 0;
    for (int i = 0; i < n; i++)
        if (g_mascara[i]) m += pow(fmin((double)TT_TAU, fabs((double)saida[i])), TT_A);
    esc = pow(m / nm, 1.0 / TT_A);
    if (esc > 1e-12) for (int i = 0; i < n; i++) saida[i] = (float)(saida[i] / esc);
    /* compressão final */
    for (int i = 0; i < n; i++) saida[i] = TT_TAU * tanhf(saida[i] / TT_TAU);
}

/* ===================== LTP / LBP ===================== */
/*
Gera os códigos uniformes (0..58) do padrão superior (cs) e inferior (ci).
Pixels fora da região válida recebem COD_INVALIDO.
USAR_LTP = 0: LBP clássico (v >= centro), só em cs (ci pode ser NULL).
*/
static void extrairCodigos(const float *im, uint8_t *cs, uint8_t *ci) {
    static const int dx[8] = {-1, 0, 1, 1, 1, 0, -1, -1};
    static const int dy[8] = {-1, -1, -1, 0, 1, 1, 1, 0};
    memset(cs, COD_INVALIDO, NPIX);
    if (ci) memset(ci, COD_INVALIDO, NPIX);
    for (int y = 1; y < ALTURA_ALVO - 1; y++)
        for (int x = 1; x < LARGURA_ALVO - 1; x++) {
            int p = y * LARGURA_ALVO + x;
            if (!g_valido[p]) continue;
            float c = im[p];
            int sup = 0, inf = 0;
            for (int i = 0; i < 8; i++) {
                float v = im[(y + dy[i]) * LARGURA_ALVO + (x + dx[i])];
#if USAR_LTP
                if (v >= c + LTP_T) sup |= 1 << i;
                if (v <= c - LTP_T) inf |= 1 << i;
#else
                if (v >= c) sup |= 1 << i;
#endif
            }
            cs[p] = (uint8_t)g_tabelaUniforme[sup];
            if (ci) ci[p] = (uint8_t)g_tabelaUniforme[inf];
        }
}

/* Histogramas por célula (só pixels válidos), normalizados L1 por histograma.
   Layout: [célula][canal][59]. Célula sem pixel válido fica zerada. */
static void histogramasLBPH(const uint8_t *cs, const uint8_t *ci, double *vetor) {
    for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) vetor[i] = 0.0;
    for (int gy = 0; gy < GRID_Y; gy++)
        for (int gx = 0; gx < GRID_X; gx++) {
            double *h = vetor + (size_t)(gy * GRID_X + gx) * BINS_LBP;
            int x0 = gx * LARGURA_ALVO / GRID_X, x1 = (gx + 1) * LARGURA_ALVO / GRID_X;
            int y0 = gy * ALTURA_ALVO / GRID_Y,  y1 = (gy + 1) * ALTURA_ALVO / GRID_Y;
            int total = 0;
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) {
                    int p = y * LARGURA_ALVO + x;
                    if (cs[p] == COD_INVALIDO) continue;
                    h[cs[p]] += 1.0;
#if USAR_LTP
                    if (ci) h[BINS_UNIF + ci[p]] += 1.0;
#endif
                    total++;
                }
            if (total > 0)
                for (int b = 0; b < BINS_LBP; b++) h[b] /= (double)total;
        }
}

/* Rosto (100x120, já alinhado) -> códigos */
static int rostoParaCodigos(const uint8_t *rosto100x120, uint8_t *cs, uint8_t *ci) {
    float *im = (float *)malloc(NPIX * sizeof(float));
    if (!im) return 0;
    normalizarIluminacao(rosto100x120, im);
    extrairCodigos(im, cs, ci);
    free(im);
    return 1;
}

/* Imagem cinza de QUALQUER tamanho -> vetor LBPH (redimensiona se preciso) */
static int cinzaParaVetor(const uint8_t *cinza, int w, int h, double *vetor) {
    uint8_t *img;
    if (w == LARGURA_ALVO && h == ALTURA_ALVO) {
        img = (uint8_t *)malloc(NPIX);
        if (img) memcpy(img, cinza, NPIX);
    } else {
        img = redimensionarBilinear(cinza, w, h, LARGURA_ALVO, ALTURA_ALVO);
    }
    if (!img) return 0;
    uint8_t *cs = (uint8_t *)malloc(NPIX), *ci = (uint8_t *)malloc(NPIX);
    if (!cs || !ci) { free(img); free(cs); free(ci); return 0; }
    rostoParaCodigos(img, cs, ci);
    histogramasLBPH(cs, ci, vetor);
    free(img); free(cs); free(ci);
    return 1;
}

/* ===================== DISTÂNCIAS ===================== */
static double chi2(const double *a, const double *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double d = a[i] - b[i], t = a[i] + b[i];
        if (t > 1e-12) s += d * d / t;
    }
    return s;
}

/* ---- Distance transform exata (Felzenszwalb) ---- */
static void dt1d(const double *f, double *d, int n, int *v, double *z) {
    int k = 0;
    v[0] = 0; z[0] = -1e18; z[1] = 1e18;
    for (int q = 1; q < n; q++) {
        double s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
        while (s <= z[k]) {
            k--;
            s = ((f[q] + (double)q * q) - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
        }
        k++; v[k] = q; z[k] = s; z[k + 1] = 1e18;
    }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < q) k++;
        d[q] = (double)(q - v[k]) * (q - v[k]) + f[v[k]];
    }
}

/* Galeria DT de UMA foto: NUM_CANAIS x 59 mapas (NPIX bytes cada), com
   w(d) = min(d, DT_TAU) quantizado em 0..255. ~1.4 MB por foto. */
static uint8_t *construirDT(const uint8_t *cs, const uint8_t *ci) {
    const int W = LARGURA_ALVO, H = ALTURA_ALVO, M = (W > H ? W : H);
    uint8_t *mapa = (uint8_t *)malloc((size_t)NUM_CANAIS * BINS_UNIF * NPIX);
    double *f = (double *)malloc(M * sizeof(double)), *d = (double *)malloc(M * sizeof(double));
    double *z = (double *)malloc((M + 1) * sizeof(double)), *img = (double *)malloc(NPIX * sizeof(double));
    int *v = (int *)malloc(M * sizeof(int));
    if (!mapa || !f || !d || !z || !img || !v) { free(mapa); free(f); free(d); free(z); free(img); free(v); return NULL; }

    for (int c = 0; c < NUM_CANAIS; c++) {
        const uint8_t *cod = (c == 0) ? cs : ci;
        for (int k = 0; k < BINS_UNIF; k++) {
            for (int p = 0; p < NPIX; p++) img[p] = (cod[p] == k) ? 0.0 : 1e9;
            for (int y = 0; y < H; y++) {                    /* linhas */
                for (int x = 0; x < W; x++) f[x] = img[y * W + x];
                dt1d(f, d, W, v, z);
                for (int x = 0; x < W; x++) img[y * W + x] = d[x];
            }
            for (int x = 0; x < W; x++) {                    /* colunas */
                for (int y = 0; y < H; y++) f[y] = img[y * W + x];
                dt1d(f, d, H, v, z);
                for (int y = 0; y < H; y++) img[y * W + x] = d[y];
            }
            uint8_t *dst = mapa + ((size_t)c * BINS_UNIF + k) * NPIX;
            for (int p = 0; p < NPIX; p++) {
                double dist = sqrt(img[p]);
                if (dist > DT_TAU) dist = DT_TAU;
                dst[p] = (uint8_t)(dist / DT_TAU * 255.0 + 0.5);
            }
        }
    }
    free(f); free(d); free(z); free(img); free(v);
    return mapa;
}

/* D(galeria, probe) = média de min(d,tau) (em pixels, 0..DT_TAU) dos códigos
   do probe nos mapas da galeria. Menor = mais parecido. */
static double distanciaDT(const uint8_t *mapaGaleria, const uint8_t *cs, const uint8_t *ci) {
    double soma = 0.0;
    long n = 0;
    for (int c = 0; c < NUM_CANAIS; c++) {
        const uint8_t *cod = (c == 0) ? cs : ci;
        for (int p = 0; p < NPIX; p++) {
            if (cod[p] == COD_INVALIDO) continue;
            soma += mapaGaleria[((size_t)c * BINS_UNIF + cod[p]) * NPIX + p];
            n++;
        }
    }
    return n ? soma / n * (DT_TAU / 255.0) : DT_TAU;
}

/* "pasta/Iara_1_20260929_150937.bmp" -> "iara" */
static void extrair_rotulo(const char *nomeArquivo, char *rotulo, size_t max) {
    char temp[512];
    snprintf(temp, sizeof(temp), "%s", nomeArquivo);
    char *base = strrchr(temp, '/');
    char *base2 = strrchr(temp, '\\');
    if (base2 && (!base || base2 > base)) base = base2;
    base = base ? base + 1 : temp;
    char *marcador = strstr(base, "_202");
    if (marcador) *marcador = '\0';
    else { char *ponto = strrchr(base, '.'); if (ponto) *ponto = '\0'; }
    size_t j = 0;
    for (size_t i = 0; base[i] != '\0' && j + 1 < max; i++) {
        unsigned char c = (unsigned char)base[i];
        if (!isdigit(c)) rotulo[j++] = (char)tolower(c);
    }
    while (j > 0 && !isalpha((unsigned char)rotulo[j - 1])) j--;
    rotulo[j] = '\0';
}

/* ===================== GALERIA: AUMENTO DE DADOS ===================== */
#ifndef AUMENTO_GALERIA
#define AUMENTO_GALERIA 2   /* 0 = só a foto | 1 = + espelhada | 2 = + espelhada + 4 deslocamentos de 2 px */
#endif
#define MAX_VARIANTES 6

/* Gera a foto original + variantes (cada uma com NPIX bytes, alocada aqui).
   Medido no leave-one-out: reduz o EER (ex.: 10,6% -> 5,6%). Retorna quantas geradas. */
static int gerarVariantes(const uint8_t *rosto, uint8_t **out, int aug) {
    int n = 0;
    out[n] = (uint8_t *)malloc(NPIX); memcpy(out[n++], rosto, NPIX);
    if (aug >= 1) { out[n] = (uint8_t *)malloc(NPIX); espelharH(rosto, out[n++]); }
    if (aug >= 2) {
        static const int sh[4][2] = {{2, 0}, {-2, 0}, {0, 2}, {0, -2}};
        for (int s = 0; s < 4; s++) { out[n] = (uint8_t *)malloc(NPIX); deslocarImg(rosto, out[n++], sh[s][0], sh[s][1]); }
    }
    return n;
}

/* ===================== CALIBRAÇÃO DO LIMIAR (leave-one-out) ===================== */
static int cmpDouble_(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/*
Entradas: n vetores LBPH da galeria, com pessoa[i] (0..L-1), foto[i] (id da foto
de origem) e original[i] (1 = foto original, 0 = variante de aumento).
Cada foto ORIGINAL vira "teste" contra todas as entradas de OUTRAS fotos; a
distância a uma pessoa é a MENOR entre as entradas dela.
Saída: limiar onde FAR = FRR (EER), taxa EER, acertos rank-1 e nº de testes.
Retorna 0 se não há dados suficientes (precisa de >= 2 fotos por pessoa e >= 2 pessoas).
*/
static int calibrarLimiar(double *const *vec, const int *pessoa, const int *foto, const int *original,
                          int n, int L, double *limiar, double *eer, int *acertos, int *testes) {
    double *gen = (double *)malloc(sizeof(double) * (n + 1));
    double *imp = (double *)malloc(sizeof(double) * ((size_t)n * L + 1));
    double *dmin = (double *)malloc(sizeof(double) * L);
    int ng = 0, ni = 0, ac = 0, nt = 0;
    for (int p = 0; p < n; p++) {
        if (!original[p]) continue;
        for (int l = 0; l < L; l++) dmin[l] = 1e300;
        for (int g = 0; g < n; g++) {
            if (foto[g] == foto[p]) continue;
            double d = chi2(vec[p], vec[g], TAMANHO_VETOR_LBPH);
            if (d < dmin[pessoa[g]]) dmin[pessoa[g]] = d;
        }
        if (dmin[pessoa[p]] >= 1e299) continue;           /* pessoa com 1 só foto: não dá para testar */
        double melhor = 1e300; int melhorL = -1;
        for (int l = 0; l < L; l++) {
            if (dmin[l] >= 1e299) continue;
            if (l == pessoa[p]) gen[ng++] = dmin[l]; else imp[ni++] = dmin[l];
            if (dmin[l] < melhor) { melhor = dmin[l]; melhorL = l; }
        }
        nt++;
        if (melhorL == pessoa[p]) ac++;
    }
    free(dmin);
    if (ng == 0 || ni == 0) { free(gen); free(imp); return 0; }
    qsort(gen, ng, sizeof(double), cmpDouble_);
    qsort(imp, ni, sizeof(double), cmpDouble_);
    double melhorGap = 1e9, bestT = 0, bestE = 1;
    for (int pass = 0; pass < 2; pass++) {
        const double *c = pass ? imp : gen; int nc = pass ? ni : ng;
        for (int i = 0; i < nc; i++) {
            double t = c[i];
            int a = 0, b = 0;
            while (a < ng && gen[a] <= t) a++;
            while (b < ni && imp[b] <= t) b++;
            double frr = 1.0 - (double)a / ng, far = (double)b / ni;
            if (fabs(far - frr) < melhorGap) { melhorGap = fabs(far - frr); bestT = t; bestE = (far + frr) / 2; }
        }
    }
    free(gen); free(imp);
    *limiar = bestT; *eer = bestE; *acertos = ac; *testes = nt;
    return 1;
}

/* ===================== LEITURA DE ARQUIVOS (opcional) ===================== */
#ifndef LBPH_SEM_LEITORES

#ifndef LBPH_SEM_JPEG
static uint8_t *lerJPEG(const char *nome, int *w, int *h) {
    FILE *f = fopen(nome, "rb");
    if (!f) return NULL;
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, f);
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_GRAYSCALE;
    jpeg_start_decompress(&cinfo);
    *w = cinfo.output_width;
    *h = cinfo.output_height;
    uint8_t *img = (uint8_t *)malloc((size_t)(*w) * (*h));
    if (img) {
        while (cinfo.output_scanline < cinfo.output_height) {
            JSAMPROW linha = img + (size_t)cinfo.output_scanline * (*w);
            jpeg_read_scanlines(&cinfo, &linha, 1);
        }
        jpeg_finish_decompress(&cinfo);
    } else {
        jpeg_abort_decompress(&cinfo);
    }
    jpeg_destroy_decompress(&cinfo);
    fclose(f);
    return img;
}
#endif

static uint32_t le32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static uint16_t le16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static uint8_t *lerBMP(const char *nome, int *w, int *h) {
    FILE *f = fopen(nome, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long tam = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (tam < 54) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc(tam);
    if (!buf || fread(buf, 1, tam, f) != (size_t)tam) { free(buf); fclose(f); return NULL; }
    fclose(f);
    if (buf[0] != 'B' || buf[1] != 'M') { free(buf); return NULL; }

    uint32_t offsetPixels = le32(buf + 10), tamDib = le32(buf + 14);
    int32_t largura = (int32_t)le32(buf + 18), alturaRaw = (int32_t)le32(buf + 22);
    int bpp = le16(buf + 28);
    uint32_t compressao = le32(buf + 30);
    int topDown = alturaRaw < 0, altura = topDown ? -alturaRaw : alturaRaw;
    if ((compressao != 0 && compressao != 3) || (bpp != 8 && bpp != 24 && bpp != 32) ||
        largura <= 0 || altura <= 0) { free(buf); return NULL; }

    const uint8_t *paleta = buf + 14 + tamDib;
    size_t stride = (((size_t)largura * bpp + 31) / 32) * 4;
    if (offsetPixels + stride * altura > (size_t)tam) { free(buf); return NULL; }
    uint8_t *img = (uint8_t *)malloc((size_t)largura * altura);
    if (!img) { free(buf); return NULL; }
    for (int y = 0; y < altura; y++) {
        int linhaArq = topDown ? y : (altura - 1 - y);
        const uint8_t *src = buf + offsetPixels + stride * linhaArq;
        for (int x = 0; x < largura; x++) {
            const uint8_t *p = (bpp == 8) ? paleta + 4 * src[x] : src + x * (bpp / 8);
            img[y * largura + x] = (uint8_t)(0.299 * p[2] + 0.587 * p[1] + 0.114 * p[0]);
        }
    }
    free(buf);
    *w = largura; *h = altura;
    return img;
}

static uint8_t *lerImagemCinza(const char *nome, int *w, int *h) {
    const char *ext = strrchr(nome, '.');
    if (ext) {
        if (!strcasecmp(ext, ".bmp")) return lerBMP(nome, w, h);
#ifndef LBPH_SEM_JPEG
        if (!strcasecmp(ext, ".jpg") || !strcasecmp(ext, ".jpeg")) return lerJPEG(nome, w, h);
#endif
    }
    return NULL;
}

#endif /* LBPH_SEM_LEITORES */

#endif /* LBPH_COMUM_H */