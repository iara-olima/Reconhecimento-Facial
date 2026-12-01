/*
============================================================
kmeans_n.c  -  (OPCIONAL) CENTRÓIDES POR PESSOA A PARTIR DE assinaturas_n.csv
============================================================
Entrada : assinaturas.csv  (gerado pelo lbph.c, separador ",")
Saída   : centroides.csv   (separador ";", como o reconhecimento_n.c lê)

ATENÇÃO: no leave-one-out feito neste projeto, comparar com a FOTO MAIS PRÓXIMA
(o que o reconhecimento_n e a câmera fazem) foi bem melhor que comparar com a
média/centróide (ex.: 173/180 contra 167/180 sob luz simulada, e EER 5,6%
contra 8,3%). Este programa é mantido só para experimentos. Formato de saída:
rotulo;foto;bins... (foto = 0), o mesmo que o reconhecimento_n lê com --csv.

Mudanças desta versão:
  0. Usa lbph_comum.h; lê a coluna extra "foto" do novo assinaturas_n.csv.
  1. Dimensões atualizadas para o novo descritor do lbph.c:
     30 células x 59 bins = 1770 (antes 25 x 256 = 6400).
  2. K-means de verdade por pessoa (antes era só a média, ou seja, k = 1).
     K_POR_PESSOA = 1 reproduz o comportamento antigo (média).
     K_POR_PESSOA = 2 separa, por exemplo, "com óculos" e "sem óculos".
     Se a pessoa tiver menos fotos que K, usa k = nº de fotos.
  3. Valida o número de colunas de cada linha (um assinaturas.csv
     antigo, de 6400 colunas, é rejeitado em vez de gerar lixo).
  4. Memória dinâmica (sem arrays gigantes na pilha) e limite de
     pessoas verificado.
  5. Saída com ";" para casar com o leitor do reconhecimento_n.c.

IMPORTANTE: NUM_BLOCOS, BINS_LBP e TAMANHO_VETOR devem ser iguais
aos do lbph.c e do reconhecimento_n.c.

Compilar:  gcc kmeans.c -o kmeans -lm
           (opcional) gcc -DK_POR_PESSOA=2 kmeans.c -o kmeans -lm
============================================================
*/

/* Dimensões e parâmetros vêm de lbph_comum.h (iguais ao lbph_n e ao reconhecimento_n) */
#define LBPH_SEM_LEITORES
#include "lbph_comum.h"
#define TAMANHO_VETOR TAMANHO_VETOR_LBPH

#define MAX_PESSOAS 200
#define MAX_ITER 100

#ifndef K_POR_PESSOA
#define K_POR_PESSOA 1
#endif

#define SEP_ENTRADA ","
#define SEP_SAIDA   ";"

/* ---------- Distância euclidiana ao quadrado ---------- */
static double dist2(const double *a, const double *b) {
    double s = 0.0;
    for (int i = 0; i < TAMANHO_VETOR; i++) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

/* ---------- Normalização L1 por célula (soma de cada célula = 1) ---------- */
static void normalizar_por_bloco(double *v) {
    for (int b = 0; b < NUM_HIST; b++) {          /* cada histograma de 59 bins soma 1 */
        double *c = v + (size_t)b * BINS_UNIF;
        double soma = 0.0;
        for (int i = 0; i < BINS_UNIF; i++) soma += c[i];
        if (soma > 0.0)
            for (int i = 0; i < BINS_UNIF; i++) c[i] /= soma;
    }
}

/*
============================================================
K-MEANS (Lloyd) PARA AS AMOSTRAS DE UMA PESSOA
============================================================
amostras : n ponteiros para vetores de TAMANHO_VETOR doubles
centros  : k vetores (saída), alocados por quem chama
Inicialização determinística por "ponto mais distante":
  centro 0 = 1ª amostra; os demais = amostra mais distante
  dos centros já escolhidos.
*/
static void kmeans_pessoa(double **amostras, int n, int k, double *centros, int *tamanhos) {
    int *atrib = malloc(n * sizeof(int));
    double *mind = malloc(n * sizeof(double));
    double *novo = malloc((size_t)k * TAMANHO_VETOR * sizeof(double));

    // --- inicialização ---
    memcpy(centros, amostras[0], TAMANHO_VETOR * sizeof(double));
    for (int i = 0; i < n; i++) mind[i] = dist2(amostras[i], centros);
    for (int c = 1; c < k; c++) {
        int melhor = 0;
        for (int i = 1; i < n; i++) if (mind[i] > mind[melhor]) melhor = i;
        memcpy(centros + (size_t)c * TAMANHO_VETOR, amostras[melhor], TAMANHO_VETOR * sizeof(double));
        for (int i = 0; i < n; i++) {
            double d = dist2(amostras[i], centros + (size_t)c * TAMANHO_VETOR);
            if (d < mind[i]) mind[i] = d;
        }
    }
    for (int i = 0; i < n; i++) atrib[i] = -1;

    // --- iterações ---
    for (int it = 0; it < MAX_ITER; it++) {
        int mudou = 0;

        for (int i = 0; i < n; i++) {
            int melhor = 0;
            double dmin = dist2(amostras[i], centros);
            for (int c = 1; c < k; c++) {
                double d = dist2(amostras[i], centros + (size_t)c * TAMANHO_VETOR);
                if (d < dmin) { dmin = d; melhor = c; }
            }
            if (atrib[i] != melhor) { atrib[i] = melhor; mudou = 1; }
        }
        if (!mudou) break;

        memset(novo, 0, (size_t)k * TAMANHO_VETOR * sizeof(double));
        for (int c = 0; c < k; c++) tamanhos[c] = 0;

        for (int i = 0; i < n; i++) {
            double *alvo = novo + (size_t)atrib[i] * TAMANHO_VETOR;
            for (int j = 0; j < TAMANHO_VETOR; j++) alvo[j] += amostras[i][j];
            tamanhos[atrib[i]]++;
        }
        for (int c = 0; c < k; c++) {
            if (tamanhos[c] == 0) continue;               // cluster vazio: mantém o centro antigo
            double *alvo = novo + (size_t)c * TAMANHO_VETOR;
            for (int j = 0; j < TAMANHO_VETOR; j++)
                centros[(size_t)c * TAMANHO_VETOR + j] = alvo[j] / tamanhos[c];
        }
    }

    // tamanhos finais
    for (int c = 0; c < k; c++) tamanhos[c] = 0;
    for (int i = 0; i < n; i++) tamanhos[atrib[i]]++;

    free(atrib);
    free(mind);
    free(novo);
}

int main(void) {
    FILE *entrada = fopen("assinaturas_n.csv", "r");
    if (!entrada) {
        printf("Erro: 'assinaturas.csv' nao encontrado! Rode o lbph primeiro.\n");
        return 1;
    }

    size_t TAM_LINHA = 1 << 20;   // 1 MB por linha (sobra para 1770 valores)
    char *linha = malloc(TAM_LINHA);
    if (!linha) { fclose(entrada); return 1; }

    if (!fgets(linha, TAM_LINHA, entrada)) {
        printf("Ficheiro vazio.\n");
        free(linha); fclose(entrada); return 1;
    }

    // --- lê todas as amostras ---
    int cap = 64, n = 0;
    double **amostras = malloc(cap * sizeof(double *));
    int *dono = malloc(cap * sizeof(int));          // índice da pessoa de cada amostra

    char rotulos[MAX_PESSOAS][256];
    int total_pessoas = 0;
    int linhas_invalidas = 0;

    printf("A ler assinaturas (esperado: %d valores por linha)...\n", TAMANHO_VETOR);

    while (fgets(linha, TAM_LINHA, entrada)) {
        linha[strcspn(linha, "\r\n")] = '\0';
        if (strlen(linha) < 10) continue;

        char *tok = strtok(linha, SEP_ENTRADA);
        if (!tok) continue;

        char rotulo[256];
        snprintf(rotulo, sizeof(rotulo), "%s", tok);

        strtok(NULL, SEP_ENTRADA);                      /* pula a coluna "foto" */
        double *v = malloc(TAMANHO_VETOR * sizeof(double));
        int lidos = 0;
        while (lidos < TAMANHO_VETOR && (tok = strtok(NULL, SEP_ENTRADA)) != NULL)
            v[lidos++] = atof(tok);

        if (lidos != TAMANHO_VETOR || strtok(NULL, SEP_ENTRADA) != NULL) {
            linhas_invalidas++;
            free(v);
            continue;
        }

        int idx = -1;
        for (int i = 0; i < total_pessoas; i++)
            if (strcmp(rotulos[i], rotulo) == 0) { idx = i; break; }
        if (idx == -1) {
            if (total_pessoas >= MAX_PESSOAS) {
                printf("Aviso: limite de %d pessoas atingido; '%s' ignorada.\n", MAX_PESSOAS, rotulo);
                free(v);
                continue;
            }
            idx = total_pessoas++;
            snprintf(rotulos[idx], sizeof(rotulos[idx]), "%s", rotulo);
        }

        if (n == cap) {
            cap *= 2;
            amostras = realloc(amostras, cap * sizeof(double *));
            dono = realloc(dono, cap * sizeof(int));
        }
        amostras[n] = v;
        dono[n] = idx;
        n++;
    }
    fclose(entrada);
    free(linha);

    if (linhas_invalidas > 0) {
        printf("ERRO: %d linha(s) com numero de colunas diferente de %d.\n"
               "      O assinaturas.csv foi gerado com o lbph.c antigo? Rode o lbph novo.\n",
               linhas_invalidas, TAMANHO_VETOR);
        return 1;
    }
    if (n == 0) {
        printf("Nenhuma amostra valida.\n");
        return 1;
    }

    // --- escreve centroides.csv ---
    FILE *saida = fopen("centroides_n.csv", "w");
    if (!saida) { printf("Erro ao criar 'centroides_n.csv'.\n"); return 1; }

    fprintf(saida, "rotulo" SEP_SAIDA "foto");
    for (int i = 0; i < TAMANHO_VETOR; i++) fprintf(saida, SEP_SAIDA "bin%d", i);
    fprintf(saida, "\n");

    printf("\n--- Centroides gerados (K_POR_PESSOA = %d) ---\n", K_POR_PESSOA);

    int total_centroides = 0;
    for (int p = 0; p < total_pessoas; p++) {
        // amostras da pessoa p
        double **do_p = malloc(n * sizeof(double *));
        int np = 0;
        for (int i = 0; i < n; i++) if (dono[i] == p) do_p[np++] = amostras[i];

        int k = (np < K_POR_PESSOA) ? np : K_POR_PESSOA;
        double *centros = malloc((size_t)k * TAMANHO_VETOR * sizeof(double));
        int *tamanhos = calloc(k, sizeof(int));

        kmeans_pessoa(do_p, np, k, centros, tamanhos);

        printf("Pessoa: %-15s | %d amostra(s) | k = %d | tamanhos:", rotulos[p], np, k);
        for (int c = 0; c < k; c++) printf(" %d", tamanhos[c]);
        printf("\n");

        for (int c = 0; c < k; c++) {
            if (tamanhos[c] == 0) continue;                // centro sem amostras: descarta
            double *v = centros + (size_t)c * TAMANHO_VETOR;
            normalizar_por_bloco(v);
            fprintf(saida, "%s" SEP_SAIDA "0", rotulos[p]);
            for (int j = 0; j < TAMANHO_VETOR; j++) fprintf(saida, SEP_SAIDA "%.5g", v[j]);
            fprintf(saida, "\n");
            total_centroides++;
        }

        free(do_p);
        free(centros);
        free(tamanhos);
    }
    fclose(saida);

    for (int i = 0; i < n; i++) free(amostras[i]);
    free(amostras);
    free(dono);

    printf("==========================================\n");
    printf("Pessoas: %d | Centroides gravados: %d\n", total_pessoas, total_centroides);
    printf("Ficheiro guardado: centroides.csv\n");
    printf("==========================================\n");
    return 0;
}