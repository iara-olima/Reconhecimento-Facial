/*
============================================================
lbph.c  -  GERAÇÃO DAS ASSINATURAS LBPH (uma por foto de treino)
============================================================
Lê "lista_imagens.txt" (um caminho por linha, .bmp ou .jpg),
extrai o histograma LBPH de cada foto e grava "assinaturas.csv".

Mudanças em relação à versão anterior:
  1. Lê BMP (8/24/32 bits) além de JPEG.
  2. Se a imagem não tiver 100x120, REDIMENSIONA (bilinear)
     em vez de recortar o centro.
  3. Equalização de histograma antes do LBP (iluminação).
  4. LBP clássico 3x3 com padrões UNIFORMES (59 bins) em vez
     de MB-LBP 9x9 com 256 bins (descritor menos esparso).
  5. O histograma só usa a região onde o LBP é válido
     (sem a borda de 1 pixel que antes entrava como código 0).
  6. Grade 5x6 (células de ~20x20 px) sobre a região válida.
  7. Rótulo extraído de qualquer extensão; "iara_1.bmp" -> "iara".

IMPORTANTE: tudo entre "INÍCIO/FIM DO BLOCO COMPARTILHADO" deve
ser IDÊNTICO em reconhecimento_n.c (e no kmeans.c, só o
TAMANHO_VETOR_LBPH). Se treino e teste divergirem, o
reconhecimento falha.

Compilar:  gcc lbph.c -o lbph -ljpeg -lm
============================================================
*/

#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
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
EXTRAÇÃO DO RÓTULO A PARTIR DO NOME DO ARQUIVO
============================================================
"pasta/Iara_1_20260929_150937.bmp" -> "iara"
*/
void extrair_rotulo(const char *nomeArquivo, char *rotulo, size_t max) {
    char temp[512];
    snprintf(temp, sizeof(temp), "%s", nomeArquivo);

    char *base = strrchr(temp, '/');
    char *base2 = strrchr(temp, '\\');
    if (base2 && (!base || base2 > base)) base = base2;
    base = base ? base + 1 : temp;

    char *marcador = strstr(base, "_202");   // corta na data
    if (marcador) *marcador = '\0';
    else {
        char *ponto = strrchr(base, '.');    // ou na extensão
        if (ponto) *ponto = '\0';
    }

    size_t j = 0;
    for (size_t i = 0; base[i] != '\0' && j + 1 < max; i++) {
        unsigned char c = (unsigned char)base[i];
        if (!isdigit(c)) rotulo[j++] = (char)tolower(c);
    }
    while (j > 0 && !isalpha((unsigned char)rotulo[j - 1])) j--; // tira "_" ou "-" finais
    rotulo[j] = '\0';
}

/*
============================================================
MAIN - PROCESSAMENTO EM LOTE
============================================================
*/
int main(void) {
    printf("Gerando assinaturas LBPH (%d celulas x %d bins = %d dimensoes)...\n",
           NUM_BLOCOS, BINS_LBP, TAMANHO_VETOR_LBPH);

    inicializarTabelaUniforme();

    FILE *lista = fopen("rostos/lista_imagens.txt", "r");
    if (!lista) { printf("Erro: 'lista_imagens.txt' nao encontrado!\n"); return 1; }

    FILE *csv = fopen("assinaturas_n.csv", "w");
    if (!csv) { printf("Erro ao criar 'assinaturas.csv'.\n"); fclose(lista); return 1; }

    fprintf(csv, "rotulo");
    for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) fprintf(csv, ",bin%d", i);
    fprintf(csv, "\n");

    double *vetor = malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    if (!vetor) { printf("Erro de memoria.\n"); fclose(lista); fclose(csv); return 1; }

    char linha[512];
    int ok = 0, falhas = 0;

    while (fgets(linha, sizeof(linha), lista)) {
        linha[strcspn(linha, "\r\n")] = '\0';
        if (strlen(linha) < 4) continue;

        char rotulo[256];
        extrair_rotulo(linha, rotulo, sizeof(rotulo));

        int w, h;
        uint8_t *cinza = lerImagemCinza(linha, &w, &h);
        if (!cinza) { printf("FALHA ao ler: %s\n", linha); falhas++; continue; }

        if (w != LARGURA_ALVO || h != ALTURA_ALVO)
            printf("Aviso: %s tem %dx%d; sera redimensionada para %dx%d.\n",
                   linha, w, h, LARGURA_ALVO, ALTURA_ALVO);

        if (!cinzaParaVetor(cinza, w, h, vetor)) {
            printf("FALHA ao processar: %s\n", linha);
            free(cinza); falhas++; continue;
        }
        free(cinza);

        fprintf(csv, "%s", rotulo);
        for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) fprintf(csv, ",%.6f", vetor[i]);
        fprintf(csv, "\n");

        printf("OK [%s]: %s\n", rotulo, linha);
        ok++;
    }

    fclose(lista);
    fclose(csv);
    free(vetor);

    printf("\n==========================================\n");
    printf("Fotos processadas: %d | falhas: %d\n", ok, falhas);
    printf("Arquivo gerado: assinaturas.csv\n");
    printf("==========================================\n");
    return 0;
}