/*
============================================================
reconhecimento_n.c  -  RECONHECIMENTO FACIAL LBPH
============================================================
Uso:
  ./reconhecimento foto.jpg
  ./reconhecimento foto.jpg --rosto X Y L A     (recorta o rosto manualmente)
  ./reconhecimento foto.jpg --limiar 7.5        (limiar de aceitação)
  ./reconhecimento foto.jpg --csv caminho/centroides.csv
  ./reconhecimento --calibrar                   (calcula o limiar com assinaturas.csv)

Melhorias em relação à versão anterior:
  1. Mesmo pipeline do treino (bloco compartilhado copiado do lbph.c):
     redimensiona (não corta o centro), equaliza o histograma,
     LBP clássico uniforme 59 bins, histograma só na região válida.
  2. Recorte opcional do rosto (--rosto X Y L A) antes do resize,
     para a foto de teste ter o mesmo enquadramento do treino.
  3. Distância QUI-QUADRADO em vez de euclidiana.
  4. Várias linhas com o mesmo rótulo (k > 1): vale a menor distância.
  5. Limiar não é mais um palpite: o modo --calibrar faz
     leave-one-out em assinaturas.csv e sugere o limiar no ponto
     em que FAR = FRR. A "similaridade" virou só indicador visual
     relativo ao limiar.
  6. Aviso de resultado ambíguo (1º e 2º lugar muito próximos).
  7. Memória dinâmica, validação do nº de colunas do CSV e
     verificação de todos os malloc.

Compilar:  gcc reconhecimento_n.c -o reconhecimento -ljpeg -lm
============================================================
*/

#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <math.h>
#include <jpeglib.h>

/* ===================== INÍCIO DO BLOCO COMPARTILHADO ===================== */

#define LARGURA_ALVO 100
#define ALTURA_ALVO  120

#define GRID_X 5
#define GRID_Y 6
#define NUM_BLOCOS (GRID_X * GRID_Y)          // 30 células
#define BINS_LBP 59                           // 58 uniformes + 1 "outros"
#define TAMANHO_VETOR_LBPH (NUM_BLOCOS * BINS_LBP) // 1770 dimensões

/* ---------- Tabela de padrões uniformes ---------- */
static int tabelaUniforme[256];

void inicializarTabelaUniforme(void) {
    int proximo = 0;
    for (int c = 0; c < 256; c++) {
        int transicoes = 0;
        for (int i = 0; i < 8; i++) {
            int b1 = (c >> i) & 1;
            int b2 = (c >> ((i + 1) % 8)) & 1;
            if (b1 != b2) transicoes++;
        }
        tabelaUniforme[c] = (transicoes <= 2) ? proximo++ : -1;
    }
    for (int c = 0; c < 256; c++) {
        if (tabelaUniforme[c] < 0) tabelaUniforme[c] = 58; // todos os não uniformes
    }
}

/* ---------- Redimensionamento bilinear ---------- */
uint8_t *redimensionarBilinear(const uint8_t *src, int sw, int sh, int dw, int dh) {
    uint8_t *dst = malloc((size_t)dw * dh);
    if (!dst) return NULL;

    for (int y = 0; y < dh; y++) {
        double sy = (y + 0.5) * sh / dh - 0.5;
        if (sy < 0) sy = 0;
        if (sy > sh - 1) sy = sh - 1;
        int y0 = (int)sy;
        int y1 = (y0 + 1 < sh) ? y0 + 1 : y0;
        double fy = sy - y0;

        for (int x = 0; x < dw; x++) {
            double sx = (x + 0.5) * sw / dw - 0.5;
            if (sx < 0) sx = 0;
            if (sx > sw - 1) sx = sw - 1;
            int x0 = (int)sx;
            int x1 = (x0 + 1 < sw) ? x0 + 1 : x0;
            double fx = sx - x0;

            double v = src[y0 * sw + x0] * (1 - fx) * (1 - fy)
                     + src[y0 * sw + x1] * fx * (1 - fy)
                     + src[y1 * sw + x0] * (1 - fx) * fy
                     + src[y1 * sw + x1] * fx * fy;
            dst[y * dw + x] = (uint8_t)(v + 0.5);
        }
    }
    return dst;
}

/* ---------- Equalização de histograma (iluminação) ---------- */
void equalizarHistograma(uint8_t *img, int n) {
    int hist[256] = {0};
    for (int i = 0; i < n; i++) hist[img[i]]++;

    int cdf[256], acc = 0, cdfMin = 0;
    for (int i = 0; i < 256; i++) {
        acc += hist[i];
        cdf[i] = acc;
        if (cdfMin == 0 && acc > 0) cdfMin = acc;
    }
    if (n == cdfMin) return; // imagem de cor única

    uint8_t mapa[256];
    for (int i = 0; i < 256; i++) {
        int v = (int)((double)(cdf[i] - cdfMin) / (n - cdfMin) * 255.0 + 0.5);
        mapa[i] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    for (int i = 0; i < n; i++) img[i] = mapa[img[i]];
}

/* ---------- LBP clássico 3x3 (uniforme). Só pixels 1..w-2 / 1..h-2 ---------- */
void calcularLBP(const uint8_t *img, int w, int h, uint8_t *saida) {
    static const int dx[8] = {-1, 0, 1, 1, 1, 0, -1, -1};
    static const int dy[8] = {-1, -1, -1, 0, 1, 1, 1, 0};

    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            uint8_t centro = img[y * w + x];
            int codigo = 0;
            for (int i = 0; i < 8; i++) {
                if (img[(y + dy[i]) * w + (x + dx[i])] >= centro) codigo |= (1 << i);
            }
            saida[y * w + x] = (uint8_t)tabelaUniforme[codigo];
        }
    }
}

/* ---------- Histograma por célula, normalizado L1, só na região válida ---------- */
void calcularHistogramaLBPH(const uint8_t *lbp, int w, int h, double *vetor) {
    for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) vetor[i] = 0.0;

    int vw = w - 2;   // largura da região válida
    int vh = h - 2;   // altura da região válida

    for (int gy = 0; gy < GRID_Y; gy++) {
        for (int gx = 0; gx < GRID_X; gx++) {
            int offset = (gy * GRID_X + gx) * BINS_LBP;
            int x0 = 1 + gx * vw / GRID_X,       x1 = 1 + (gx + 1) * vw / GRID_X;
            int y0 = 1 + gy * vh / GRID_Y,       y1 = 1 + (gy + 1) * vh / GRID_Y;

            int total = 0;
            for (int y = y0; y < y1; y++) {
                for (int x = x0; x < x1; x++) {
                    vetor[offset + lbp[y * w + x]] += 1.0;
                    total++;
                }
            }
            if (total > 0) {
                for (int b = 0; b < BINS_LBP; b++) vetor[offset + b] /= (double)total;
            }
        }
    }
}

/* ---------- Pipeline: imagem cinza (qualquer tamanho) -> vetor LBPH ---------- */
int cinzaParaVetor(const uint8_t *cinza, int w, int h, double *vetor) {
    uint8_t *img = NULL;

    if (w == LARGURA_ALVO && h == ALTURA_ALVO) {
        img = malloc((size_t)w * h);
        if (img) memcpy(img, cinza, (size_t)w * h);
    } else {
        img = redimensionarBilinear(cinza, w, h, LARGURA_ALVO, ALTURA_ALVO);
    }
    if (!img) return 0;

    equalizarHistograma(img, LARGURA_ALVO * ALTURA_ALVO);

    uint8_t *lbp = calloc((size_t)LARGURA_ALVO * ALTURA_ALVO, 1);
    if (!lbp) { free(img); return 0; }

    calcularLBP(img, LARGURA_ALVO, ALTURA_ALVO, lbp);
    calcularHistogramaLBPH(lbp, LARGURA_ALVO, ALTURA_ALVO, vetor);

    free(img);
    free(lbp);
    return 1;
}

/* ---------- Leitura de JPEG (já em tons de cinza) ---------- */
uint8_t *lerJPEG(const char *nome, int *w, int *h) {
    FILE *f = fopen(nome, "rb");
    if (!f) return NULL;

    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, f);
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_GRAYSCALE; // libjpeg usa 0.299R+0.587G+0.114B
    jpeg_start_decompress(&cinfo);

    *w = cinfo.output_width;
    *h = cinfo.output_height;
    uint8_t *img = malloc((size_t)(*w) * (*h));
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

/* ---------- Leitura de BMP sem compressão (8, 24 ou 32 bits) ---------- */
static uint32_t le32(const uint8_t *p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t le16(const uint8_t *p) { return p[0] | (p[1] << 8); }

uint8_t *lerBMP(const char *nome, int *w, int *h) {
    FILE *f = fopen(nome, "rb");
    if (!f) return NULL;

    fseek(f, 0, SEEK_END);
    long tam = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (tam < 54) { fclose(f); return NULL; }

    uint8_t *buf = malloc(tam);
    if (!buf || fread(buf, 1, tam, f) != (size_t)tam) { free(buf); fclose(f); return NULL; }
    fclose(f);

    if (buf[0] != 'B' || buf[1] != 'M') { free(buf); return NULL; }

    uint32_t offsetPixels = le32(buf + 10);
    uint32_t tamDib       = le32(buf + 14);
    int32_t  largura      = (int32_t)le32(buf + 18);
    int32_t  alturaRaw    = (int32_t)le32(buf + 22);
    int      bpp          = le16(buf + 28);
    uint32_t compressao   = le32(buf + 30);
    int      topDown      = alturaRaw < 0;
    int      altura       = topDown ? -alturaRaw : alturaRaw;

    if (compressao != 0 && compressao != 3) { free(buf); return NULL; }
    if (bpp != 8 && bpp != 24 && bpp != 32)  { free(buf); return NULL; }
    if (largura <= 0 || altura <= 0)         { free(buf); return NULL; }

    const uint8_t *paleta = buf + 14 + tamDib; // 4 bytes (B,G,R,0) por entrada
    size_t stride = (((size_t)largura * bpp + 31) / 32) * 4;
    if (offsetPixels + stride * altura > (size_t)tam) { free(buf); return NULL; }

    uint8_t *img = malloc((size_t)largura * altura);
    if (!img) { free(buf); return NULL; }

    for (int y = 0; y < altura; y++) {
        int linhaArq = topDown ? y : (altura - 1 - y);
        const uint8_t *src = buf + offsetPixels + stride * linhaArq;
        for (int x = 0; x < largura; x++) {
            const uint8_t *p = (bpp == 8) ? paleta + 4 * src[x]      // B,G,R,0
                                          : src + x * (bpp / 8);     // B,G,R(,A)
            img[y * largura + x] = (uint8_t)(0.299 * p[2] + 0.587 * p[1] + 0.114 * p[0]);
        }
    }
    free(buf);
    *w = largura;
    *h = altura;
    return img;
}

/* ---------- Escolhe o leitor pela extensão ---------- */
uint8_t *lerImagemCinza(const char *nome, int *w, int *h) {
    const char *ext = strrchr(nome, '.');
    if (ext) {
        if (!strcasecmp(ext, ".bmp")) return lerBMP(nome, w, h);
        if (!strcasecmp(ext, ".jpg") || !strcasecmp(ext, ".jpeg")) return lerJPEG(nome, w, h);
    }
    return NULL;
}

/* ====================== FIM DO BLOCO COMPARTILHADO ====================== */

/*
============================================================
PARTE ESPECÍFICA DO RECONHECIMENTO
============================================================
*/

#define CAMINHO_CENTROIDES_PADRAO "centroides_n.csv"
#define CAMINHO_ASSINATURAS       "assinaturas_n.csv"
//#define FOTO_PADRAO               "iara1_20260929_150937_061319.jpg"
#define FOTO_PADRAO               "eu2.jpeg"
/* Limiar PROVISÓRIO. Rode "--calibrar" com várias fotos de cada pessoa
   e use o valor sugerido (--limiar X ou altere aqui). */
#define LIMIAR_PADRAO 8.0

/* Se o 1º e o 2º colocados (rótulos diferentes) diferirem menos que isso
   (em fração da distância do 2º), o resultado é marcado como ambíguo. */
#define MARGEM_AMBIGUIDADE 0.05

typedef struct {
    char rotulo[256];
    double *vetor;
} Amostra;

typedef struct {
    char rotulo[256];
    double distancia;      // menor distância entre os centróides do rótulo
    int num_centroides;
    double similaridade;   // só para a barra visual (0..100)
} Resultado;

/* ---------- Distância qui-quadrado entre histogramas ---------- */
static double chi2(const double *a, const double *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double d = a[i] - b[i], t = a[i] + b[i];
        if (t > 1e-12) s += d * d / t;
    }
    return s;
}

/* ---------- Lê um CSV (rótulo + TAMANHO_VETOR valores), pula o cabeçalho ---------- */
static Amostra *carregarCSV(const char *caminho, const char *sep, int *total) {
    *total = 0;
    FILE *f = fopen(caminho, "r");
    if (!f) { printf("Erro: '%s' nao encontrado.\n", caminho); return NULL; }

    size_t TAM_LINHA = 1 << 20;
    char *linha = malloc(TAM_LINHA);
    if (!linha) { fclose(f); return NULL; }

    if (!fgets(linha, TAM_LINHA, f)) { printf("Erro: '%s' vazio.\n", caminho); free(linha); fclose(f); return NULL; }

    int cap = 16, n = 0;
    Amostra *a = malloc(cap * sizeof(Amostra));
    if (!a) { free(linha); fclose(f); return NULL; }

    while (fgets(linha, TAM_LINHA, f)) {
        linha[strcspn(linha, "\r\n")] = '\0';
        if (strlen(linha) < 10) continue;

        char *tok = strtok(linha, sep);
        if (!tok) continue;

        if (n == cap) {
            cap *= 2;
            Amostra *novo = realloc(a, cap * sizeof(Amostra));
            if (!novo) { fclose(f); free(linha); return NULL; }
            a = novo;
        }

        snprintf(a[n].rotulo, sizeof(a[n].rotulo), "%s", tok);
        a[n].vetor = malloc(TAMANHO_VETOR_LBPH * sizeof(double));
        if (!a[n].vetor) { fclose(f); free(linha); return NULL; }

        int lidos = 0;
        while (lidos < TAMANHO_VETOR_LBPH && (tok = strtok(NULL, sep)) != NULL)
            a[n].vetor[lidos++] = atof(tok);

        if (lidos != TAMANHO_VETOR_LBPH || strtok(NULL, sep) != NULL) {
            printf("Erro: linha %d de '%s' tem numero de colunas diferente de %d.\n"
                   "      O arquivo foi gerado com o lbph/kmeans antigos? Gere de novo.\n",
                   n + 2, caminho, TAMANHO_VETOR_LBPH);
            free(a[n].vetor);
            for (int i = 0; i < n; i++) free(a[i].vetor);
            free(a); free(linha); fclose(f);
            return NULL;
        }
        n++;
    }
    fclose(f);
    free(linha);
    *total = n;
    return a;
}

static void liberarAmostras(Amostra *a, int n) {
    for (int i = 0; i < n; i++) free(a[i].vetor);
    free(a);
}

/* ---------- Recorte manual do rosto (limitado às bordas da imagem) ---------- */
static uint8_t *recortar(const uint8_t *src, int w, int h, int x, int y, int cw, int ch,
                         int *ow, int *oh) {
    if (x < 0) { cw += x; x = 0; }
    if (y < 0) { ch += y; y = 0; }
    if (x + cw > w) cw = w - x;
    if (y + ch > h) ch = h - y;
    if (cw < 8 || ch < 8) return NULL;

    uint8_t *dst = malloc((size_t)cw * ch);
    if (!dst) return NULL;
    for (int j = 0; j < ch; j++)
        memcpy(dst + (size_t)j * cw, src + (size_t)(y + j) * w + x, cw);
    *ow = cw;
    *oh = ch;
    return dst;
}

/* ---------- Ordenação ---------- */
static int compararResultados(const void *a, const void *b) {
    double da = ((const Resultado *)a)->distancia, db = ((const Resultado *)b)->distancia;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}
static int compararDoubles(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* ---------- Barra visual: 100% em d=0, 50% em d=limiar, 0% em d>=2*limiar ---------- */
static void imprimirBarra(double percentual) {
    int tam = 20, cheio = (int)((percentual / 100.0) * tam);
    printf("[");
    for (int i = 0; i < tam; i++) putchar(i < cheio ? '=' : ' ');
    printf("] %.1f%%", percentual);
}

/* ---------- Número de elementos <= t em um vetor ordenado ---------- */
static int contarMenorIgual(const double *v, int n, double t) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (v[mid] <= t) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/*
============================================================
MODO CALIBRAÇÃO (leave-one-out em assinaturas.csv)
============================================================
Para cada foto de treino, remove-a, refaz a média da própria pessoa
(sem ela) e compara com a média de todas as pessoas:
  - mesma pessoa      -> distância GENUÍNA
  - pessoa diferente  -> distância IMPOSTORA
O limiar sugerido é onde FAR (impostor aceito) = FRR (genuino rejeitado).
Precisa de >= 2 fotos por pessoa e >= 2 pessoas.
*/
static int calibrar(void) {
    int n;
    Amostra *a = carregarCSV(CAMINHO_ASSINATURAS, ",", &n);
    if (!a) return 1;

    char (*rot)[256] = malloc((size_t)n * sizeof(*rot));
    int *idx = malloc(n * sizeof(int));
    int L = 0;
    for (int i = 0; i < n; i++) {
        int k = -1;
        for (int j = 0; j < L; j++) if (strcmp(rot[j], a[i].rotulo) == 0) { k = j; break; }
        if (k < 0) { k = L++; snprintf(rot[k], 256, "%s", a[i].rotulo); }
        idx[i] = k;
    }

    double *soma = calloc((size_t)L * TAMANHO_VETOR_LBPH, sizeof(double));
    int *cont = calloc(L, sizeof(int));
    for (int i = 0; i < n; i++) {
        cont[idx[i]]++;
        for (int j = 0; j < TAMANHO_VETOR_LBPH; j++) soma[(size_t)idx[i] * TAMANHO_VETOR_LBPH + j] += a[i].vetor[j];
    }

    double *G = malloc((size_t)n * L * sizeof(double)), *I = malloc((size_t)n * L * sizeof(double));
    double *c = malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    int nG = 0, nI = 0;

    for (int i = 0; i < n; i++) {
        for (int l = 0; l < L; l++) {
            const double *s = soma + (size_t)l * TAMANHO_VETOR_LBPH;
            if (l == idx[i]) {
                if (cont[l] < 2) continue;
                for (int j = 0; j < TAMANHO_VETOR_LBPH; j++) c[j] = (s[j] - a[i].vetor[j]) / (cont[l] - 1);
                G[nG++] = chi2(a[i].vetor, c, TAMANHO_VETOR_LBPH);
            } else {
                for (int j = 0; j < TAMANHO_VETOR_LBPH; j++) c[j] = s[j] / cont[l];
                I[nI++] = chi2(a[i].vetor, c, TAMANHO_VETOR_LBPH);
            }
        }
    }

    printf("\n==========================================\n");
    printf("  CALIBRACAO (leave-one-out)\n");
    printf("==========================================\n");
    printf("Fotos: %d | Pessoas: %d\n", n, L);
    printf("Comparacoes genuinas: %d | impostoras: %d\n", nG, nI);

    int rc = 0;
    if (nG == 0 || nI == 0) {
        printf("Dados insuficientes: preciso de >= 2 fotos por pessoa e >= 2 pessoas.\n");
        rc = 1;
    } else {
        qsort(G, nG, sizeof(double), compararDoubles);
        qsort(I, nI, sizeof(double), compararDoubles);

        double mG = 0, mI = 0;
        for (int i = 0; i < nG; i++) mG += G[i];
        for (int i = 0; i < nI; i++) mI += I[i];
        printf("Genuinas : media %.3f | min %.3f | max %.3f\n", mG / nG, G[0], G[nG - 1]);
        printf("Impostoras: media %.3f | min %.3f | max %.3f\n", mI / nI, I[0], I[nI - 1]);

        double melhorT = 0, melhorGap = 1e9, melhorFAR = 0, melhorFRR = 0;
        for (int pass = 0; pass < 2; pass++) {
            const double *cand = pass ? I : G;
            int nc = pass ? nI : nG;
            for (int i = 0; i < nc; i++) {
                double t = cand[i];
                double taxaFR = 1.0 - (double)contarMenorIgual(G, nG, t) / nG;
                double taxaFA = (double)contarMenorIgual(I, nI, t) / nI;
                double gap = fabs(taxaFA - taxaFR);
                if (gap < melhorGap) { melhorGap = gap; melhorT = t; melhorFAR = taxaFA; melhorFRR = taxaFR; }
            }
        }
        printf("\nLimiar sugerido (FAR ~ FRR): %.3f   (FAR %.1f%% | FRR %.1f%%)\n",
               melhorT, melhorFAR * 100, melhorFRR * 100);
        if (G[nG - 1] < I[0])
            printf("As distribuicoes NAO se sobrepoem: qualquer limiar entre %.3f e %.3f separa tudo.\n",
                   G[nG - 1], I[0]);
        printf("Use:  ./reconhecimento foto.jpg --limiar %.3f\n", melhorT);
        printf("Obs.: com poucas fotos o limiar e pouco confiavel; use varias por pessoa.\n");
    }
    printf("==========================================\n");

    free(G); free(I); free(c); free(soma); free(cont); free(rot); free(idx);
    liberarAmostras(a, n);
    return rc;
}

/*
============================================================
MAIN
============================================================
*/
int main(int argc, char **argv) {
    const char *foto = FOTO_PADRAO;
    const char *caminhoCsv = CAMINHO_CENTROIDES_PADRAO;
    double limiar = LIMIAR_PADRAO;
    int temRosto = 0, rx = 0, ry = 0, rw = 0, rh = 0, modoCalibrar = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--calibrar")) modoCalibrar = 1;
        else if (!strcmp(argv[i], "--limiar") && i + 1 < argc) limiar = atof(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) caminhoCsv = argv[++i];
        else if (!strcmp(argv[i], "--rosto") && i + 4 < argc) {
            temRosto = 1;
            rx = atoi(argv[++i]); ry = atoi(argv[++i]); rw = atoi(argv[++i]); rh = atoi(argv[++i]);
        } else if (argv[i][0] != '-') foto = argv[i];
        else { printf("Argumento desconhecido ou incompleto: %s\n", argv[i]); return 1; }
    }

    inicializarTabelaUniforme();
    if (modoCalibrar) return calibrar();

    /* --- carrega centróides --- */
    int total_centroides;
    Amostra *cent = carregarCSV(caminhoCsv, ";", &total_centroides);
    if (!cent) return 1;
    if (total_centroides == 0) { printf("Nenhum centroide em '%s'.\n", caminhoCsv); free(cent); return 1; }

    printf("\n==========================================\n");
    printf("  RECONHECIMENTO FACIAL - LBPH\n");
    printf("==========================================\n");
    printf("Foto de teste: %s\n", foto);

    /* --- lê, (recorta), redimensiona, equaliza e extrai o vetor --- */
    int w, h;
    uint8_t *cinza = lerImagemCinza(foto, &w, &h);
    if (!cinza) { printf("Erro ao ler '%s' (use .jpg ou .bmp).\n", foto); liberarAmostras(cent, total_centroides); return 1; }

    if (temRosto) {
        int cw, ch;
        uint8_t *rec = recortar(cinza, w, h, rx, ry, rw, rh, &cw, &ch);
        if (!rec) { printf("Erro: retangulo --rosto invalido para imagem %dx%d.\n", w, h); free(cinza); liberarAmostras(cent, total_centroides); return 1; }
        free(cinza);
        cinza = rec; w = cw; h = ch;
        printf("Recorte do rosto: x=%d y=%d %dx%d\n", rx, ry, w, h);
    } else {
        double proporcao = ((double)w / h) / ((double)LARGURA_ALVO / ALTURA_ALVO);
        if (fabs(proporcao - 1.0) > 0.10)
            printf("AVISO: imagem %dx%d nao tem a proporcao do modelo (%dx%d); o rosto sera\n"
                   "       deformado. Use --rosto X Y L A (ou detecte o rosto) antes de comparar.\n",
                   w, h, LARGURA_ALVO, ALTURA_ALVO);
    }

    double *vetor = malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    if (!vetor || !cinzaParaVetor(cinza, w, h, vetor)) {
        printf("Erro ao processar a foto.\n");
        free(cinza); free(vetor); liberarAmostras(cent, total_centroides);
        return 1;
    }
    free(cinza);

    /* --- menor distância por rótulo --- */
    Resultado *res = calloc(total_centroides, sizeof(Resultado));
    int nr = 0;
    for (int i = 0; i < total_centroides; i++) {
        double d = chi2(vetor, cent[i].vetor, TAMANHO_VETOR_LBPH);
        int k = -1;
        for (int j = 0; j < nr; j++) if (strcmp(res[j].rotulo, cent[i].rotulo) == 0) { k = j; break; }
        if (k < 0) {
            k = nr++;
            snprintf(res[k].rotulo, sizeof(res[k].rotulo), "%s", cent[i].rotulo);
            res[k].distancia = d;
        } else if (d < res[k].distancia) res[k].distancia = d;
        res[k].num_centroides++;
    }
    for (int i = 0; i < nr; i++) {
        double s = (1.0 - res[i].distancia / (2.0 * limiar)) * 100.0;
        res[i].similaridade = s < 0 ? 0 : (s > 100 ? 100 : s);
    }
    qsort(res, nr, sizeof(Resultado), compararResultados);

    /* --- resultado --- */
    printf("\n------------------------------------------\n");
    printf("   RESULTADO DO RECONHECIMENTO\n");
    printf("------------------------------------------\n");

    if (res[0].distancia <= limiar) {
        printf(">> STATUS: RECONHECIDO! <<\n");
        printf(">> PESSOA IDENTIFICADA: %s <<\n", res[0].rotulo);
        printf("   Distancia qui-quadrado: %.4f (limiar %.2f)\n", res[0].distancia, limiar);
    } else {
        printf(">> STATUS: ALERTA - PESSOA DESCONHECIDA! <<\n");
        printf("   (O mais proximo foi '%s', mas a distancia %.4f esta acima do limiar %.2f)\n",
               res[0].rotulo, res[0].distancia, limiar);
    }
    if (nr > 1 && (res[1].distancia - res[0].distancia) / res[1].distancia < MARGEM_AMBIGUIDADE)
        printf("   AVISO: resultado ambiguo - '%s' esta quase tao proximo (%.4f).\n",
               res[1].rotulo, res[1].distancia);

    printf("\n------------------------------------------\n");
    printf("  RANKING (menor distancia por pessoa)\n");
    printf("------------------------------------------\n");
    printf("%-4s | %-18s | %-10s | %s\n", "Pos", "Pessoa/Rotulo", "Distancia", "Proximidade (100% = d 0, 50% = limiar)");
    printf("-----+--------------------+------------+---------------------------------\n");
    for (int i = 0; i < nr; i++) {
        printf("%-4d | %-18s | %-10.4f | ", i + 1, res[i].rotulo, res[i].distancia);
        imprimirBarra(res[i].similaridade);
        printf("\n");
    }
    printf("==========================================\n\n");

    free(res);
    free(vetor);
    liberarAmostras(cent, total_centroides);
    return 0;
}