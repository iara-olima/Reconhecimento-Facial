/*
============================================================
reconhecimento_n.c  -  RECONHECIMENTO FACIAL (LTP + Tan&Triggs)
============================================================
Uso:
  ./reconhecimento_n teste.bmp                 (rosto já alinhado, ver abaixo)
  ./reconhecimento_n foto.jpg --rosto X Y L A  (recorta o rosto manualmente)
  ./reconhecimento_n teste.bmp --limiar 95     (limiar de aceitação)
  ./reconhecimento_n teste.bmp --csv assinaturas_n.csv
  ./reconhecimento_n --calibrar                (calcula o limiar: leave-one-out)

Fluxo completo:
  1) ./detectar_rosto --lista lista.txt --pasta rostos/   (detecta e alinha)
  2) ./lbph_n                                              (gera assinaturas_n.csv)
  3) ./reconhecimento_n --calibrar                         (sugere o limiar)
  4) ./detectar_rosto foto.jpg teste.bmp && ./reconhecimento_n teste.bmp --limiar X
  (ou use direto a webcam: ./camera)

Mudanças em relação à versão anterior:
  1. Pipeline idêntico ao do treino, vindo de lbph_comum.h
     (Tan&Triggs + máscara + LTP + células 10x12).
  2. Compara com TODAS as fotos da galeria (inclusive as variantes de
     aumento de dados) e usa, para cada pessoa, a MENOR distância.
     No leave-one-out isso foi bem melhor que comparar com a média
     (centróide) da pessoa.
  3. O limiar vem de --calibrar (leave-one-out, FAR = FRR).
  4. Aviso de resultado ambíguo (1º e 2º lugar muito próximos).

Compilar:  gcc -O2 reconhecimento_n.c -o reconhecimento_n -ljpeg -lm
           (sem libjpeg: -DLBPH_SEM_JPEG)
============================================================
*/
#include "lbph_comum.h"

#define CAMINHO_CSV_PADRAO "assinaturas_n.csv"
#define FOTO_PADRAO        "teste.bmp"
/* Limiar PROVISÓRIO: rode "--calibrar" e passe o valor com --limiar (ou altere aqui). */
#ifndef LIMIAR_PADRAO
#define LIMIAR_PADRAO 124.5
#endif
/* 1º e 2º colocados (pessoas diferentes) com diferença relativa menor que isso = ambíguo */
#define MARGEM_AMBIGUIDADE 0.05

typedef struct { char rotulo[128]; int foto; double *vetor; } Entrada;
typedef struct { char rotulo[128]; double distancia; int n; double similaridade; } Resultado;

/* ---------- Lê CSV: rotulo<sep>foto<sep>valores... (sep detectado no cabeçalho) ---------- */
static Entrada *carregarCSV(const char *caminho, int *total) {
    *total = 0;
    FILE *f = fopen(caminho, "r");
    if (!f) { printf("Erro: '%s' nao encontrado. Rode ./lbph_n primeiro.\n", caminho); return NULL; }
    size_t TAM = (size_t)1 << 21;
    char *linha = (char *)malloc(TAM);
    if (!linha || !fgets(linha, (int)TAM, f)) { printf("Erro: '%s' vazio.\n", caminho); free(linha); fclose(f); return NULL; }
    const char *sep = strchr(linha, ';') ? ";" : ",";
    if (strncmp(linha, "rotulo", 6) != 0 || !strstr(linha, "foto")) {
        printf("Erro: '%s' esta no formato antigo. Gere de novo com ./lbph_n\n", caminho);
        free(linha); fclose(f); return NULL;
    }
    int cap = 64, n = 0;
    Entrada *a = (Entrada *)malloc(cap * sizeof(Entrada));
    while (fgets(linha, (int)TAM, f)) {
        linha[strcspn(linha, "\r\n")] = '\0';
        if (strlen(linha) < 10) continue;
        char *tok = strtok(linha, sep);
        if (!tok) continue;
        if (n == cap) { cap *= 2; a = (Entrada *)realloc(a, cap * sizeof(Entrada)); }
        snprintf(a[n].rotulo, sizeof(a[n].rotulo), "%s", tok);
        tok = strtok(NULL, sep);
        a[n].foto = tok ? atoi(tok) : 0;
        a[n].vetor = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
        int lidos = 0;
        while (lidos < TAMANHO_VETOR_LBPH && (tok = strtok(NULL, sep)) != NULL) a[n].vetor[lidos++] = atof(tok);
        if (lidos != TAMANHO_VETOR_LBPH || strtok(NULL, sep) != NULL) {
            printf("Erro: linha %d de '%s' tem numero de colunas diferente de %d.\n"
                   "      O CSV foi gerado com outros parametros (-D) ou com a versao antiga? Gere de novo.\n",
                   n + 2, caminho, TAMANHO_VETOR_LBPH);
            for (int i = 0; i <= n; i++) free(a[i].vetor);
            free(a); free(linha); fclose(f);
            return NULL;
        }
        n++;
    }
    fclose(f); free(linha);
    *total = n;
    return a;
}

static void liberar(Entrada *a, int n) { for (int i = 0; i < n; i++) free(a[i].vetor); free(a); }

/* ---------- Recorte manual ---------- */
static uint8_t *recortar(const uint8_t *src, int w, int h, int x, int y, int cw, int ch, int *ow, int *oh) {
    if (x < 0) { cw += x; x = 0; }
    if (y < 0) { ch += y; y = 0; }
    if (x + cw > w) cw = w - x;
    if (y + ch > h) ch = h - y;
    if (cw < 8 || ch < 8) return NULL;
    uint8_t *dst = (uint8_t *)malloc((size_t)cw * ch);
    if (!dst) return NULL;
    for (int j = 0; j < ch; j++) memcpy(dst + (size_t)j * cw, src + (size_t)(y + j) * w + x, cw);
    *ow = cw; *oh = ch;
    return dst;
}

static int compararResultados(const void *a, const void *b) {
    double da = ((const Resultado *)a)->distancia, db = ((const Resultado *)b)->distancia;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

static void imprimirBarra(double percentual) {
    int tam = 20, cheio = (int)((percentual / 100.0) * tam);
    printf("[");
    for (int i = 0; i < tam; i++) putchar(i < cheio ? '=' : ' ');
    printf("] %.1f%%", percentual);
}

/* ---------- Calibração (leave-one-out) ---------- */
static int calibrar(const char *caminhoCsv) {
    int n;
    Entrada *a = carregarCSV(caminhoCsv, &n);
    if (!a) return 1;

    char rot[256][128]; int L = 0;
    int *pessoa = (int *)malloc(n * sizeof(int)), *foto = (int *)malloc(n * sizeof(int)), *orig = (int *)malloc(n * sizeof(int));
    double **vec = (double **)malloc(n * sizeof(double *));
    for (int i = 0; i < n; i++) {
        int k = -1;
        for (int j = 0; j < L; j++) if (!strcmp(rot[j], a[i].rotulo)) { k = j; break; }
        if (k < 0) { if (L >= 256) { printf("Muitas pessoas.\n"); return 1; } k = L++; snprintf(rot[k], 128, "%s", a[i].rotulo); }
        pessoa[i] = k; foto[i] = a[i].foto; vec[i] = a[i].vetor;
        orig[i] = (i == 0) || (a[i].foto != a[i - 1].foto);    /* 1ª linha de cada foto = original */
    }

    double limiar, eer; int acertos, testes;
    printf("\n==========================================\n");
    printf("  CALIBRACAO (leave-one-out)\n");
    printf("==========================================\n");
    printf("Linhas na galeria: %d | Pessoas: %d\n", n, L);
    if (!calibrarLimiar(vec, pessoa, foto, orig, n, L, &limiar, &eer, &acertos, &testes)) {
        printf("Dados insuficientes: preciso de >= 2 fotos por pessoa e >= 2 pessoas\n"
               "(e do CSV de assinaturas, nao do de centroides).\n");
    } else {
        printf("Acertos rank-1: %d/%d (%.1f%%)\n", acertos, testes, 100.0 * acertos / testes);
        printf("EER: %.1f%%\n", eer * 100);
        printf("\nLimiar sugerido (FAR ~ FRR): %.2f\n", limiar);
        printf("Use:  ./reconhecimento_n teste.bmp --limiar %.2f\n", limiar);
        printf("Obs.: com poucas fotos o limiar e pouco confiavel; use varias por pessoa,\n"
               "      em luzes diferentes, e inclua fotos de quem NAO esta cadastrado.\n");
    }
    printf("==========================================\n");
    free(pessoa); free(foto); free(orig); free(vec); liberar(a, n);
    return 0;
}

int main(int argc, char **argv) {
    const char *foto = FOTO_PADRAO, *caminhoCsv = CAMINHO_CSV_PADRAO;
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

    inicializarLBPH();
    if (modoCalibrar) return calibrar(caminhoCsv);

    int total;
    Entrada *gal = carregarCSV(caminhoCsv, &total);
    if (!gal) return 1;
    if (total == 0) { printf("Nenhuma assinatura em '%s'.\n", caminhoCsv); free(gal); return 1; }

    printf("\n==========================================\n");
    printf("  RECONHECIMENTO FACIAL - LTP + Tan&Triggs\n");
    printf("==========================================\n");
    printf("Foto de teste: %s\n", foto);

    int w, h;
    uint8_t *cinza = lerImagemCinza(foto, &w, &h);
    if (!cinza) { printf("Erro ao ler '%s' (use .jpg ou .bmp).\n", foto); liberar(gal, total); return 1; }

    if (temRosto) {
        int cw, ch;
        uint8_t *rec = recortar(cinza, w, h, rx, ry, rw, rh, &cw, &ch);
        if (!rec) { printf("Erro: retangulo --rosto invalido para imagem %dx%d.\n", w, h); free(cinza); liberar(gal, total); return 1; }
        free(cinza); cinza = rec; w = cw; h = ch;
        printf("Recorte do rosto: x=%d y=%d %dx%d\n", rx, ry, w, h);
    } else {
        double proporcao = ((double)w / h) / ((double)LARGURA_ALVO / ALTURA_ALVO);
        if (fabs(proporcao - 1.0) > 0.10)
            printf("AVISO: imagem %dx%d nao tem a proporcao do modelo (%dx%d); o rosto sera deformado.\n"
                   "       Use ./detectar_rosto antes, ou --rosto X Y L A.\n", w, h, LARGURA_ALVO, ALTURA_ALVO);
    }

    double *vetor = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    if (!vetor || !cinzaParaVetor(cinza, w, h, vetor)) {
        printf("Erro ao processar a foto.\n");
        free(cinza); free(vetor); liberar(gal, total); return 1;
    }
    free(cinza);

    /* menor distância por pessoa */
    Resultado *res = (Resultado *)calloc(total, sizeof(Resultado));
    int nr = 0;
    for (int i = 0; i < total; i++) {
        double d = chi2(vetor, gal[i].vetor, TAMANHO_VETOR_LBPH);
        int k = -1;
        for (int j = 0; j < nr; j++) if (!strcmp(res[j].rotulo, gal[i].rotulo)) { k = j; break; }
        if (k < 0) { k = nr++; snprintf(res[k].rotulo, sizeof(res[k].rotulo), "%s", gal[i].rotulo); res[k].distancia = d; }
        else if (d < res[k].distancia) res[k].distancia = d;
        res[k].n++;
    }
    for (int i = 0; i < nr; i++) {
        double s = (1.0 - res[i].distancia / (2.0 * limiar)) * 100.0;
        res[i].similaridade = s < 0 ? 0 : (s > 100 ? 100 : s);
    }
    qsort(res, nr, sizeof(Resultado), compararResultados);

    printf("\n------------------------------------------\n");
    printf("   RESULTADO DO RECONHECIMENTO\n");
    printf("------------------------------------------\n");
    if (res[0].distancia <= limiar) {
        printf(">> STATUS: RECONHECIDO! <<\n");
        printf(">> PESSOA IDENTIFICADA: %s <<\n", res[0].rotulo);
        printf("   Distancia qui-quadrado: %.2f (limiar %.2f)\n", res[0].distancia, limiar);
    } else {
        printf(">> STATUS: ALERTA - PESSOA DESCONHECIDA! <<\n");
        printf("   (O mais proximo foi '%s', mas a distancia %.2f esta acima do limiar %.2f)\n",
               res[0].rotulo, res[0].distancia, limiar);
    }
    if (nr > 1 && (res[1].distancia - res[0].distancia) / res[1].distancia < MARGEM_AMBIGUIDADE)
        printf("   AVISO: resultado ambiguo - '%s' esta quase tao proximo (%.2f).\n", res[1].rotulo, res[1].distancia);

    printf("\n------------------------------------------\n");
    printf("  RANKING (menor distancia por pessoa)\n");
    printf("------------------------------------------\n");
    printf("%-4s | %-18s | %-10s | %s\n", "Pos", "Pessoa/Rotulo", "Distancia", "Proximidade (100% = d 0, 50% = limiar)");
    printf("-----+--------------------+------------+---------------------------------\n");
    for (int i = 0; i < nr; i++) {
        printf("%-4d | %-18s | %-10.2f | ", i + 1, res[i].rotulo, res[i].distancia);
        imprimirBarra(res[i].similaridade);
        printf("\n");
    }
    printf("==========================================\n\n");

    free(res); free(vetor); liberar(gal, total);
    return 0;
}