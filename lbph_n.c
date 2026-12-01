/*
============================================================
lbph_n.c  -  GERAÇÃO DAS ASSINATURAS (uma ou mais linhas por foto)
============================================================
Lê "rostos/lista_imagens.txt" (rostos 100x120 gerados pelo detectar_rosto),
aplica o pipeline de lbph_comum.h e grava "assinaturas_n.csv":

   rotulo,foto,bin0,bin1,...

  - foto : número da foto de origem (as variantes de aumento de dados
           compartilham o número da foto original; a 1ª linha de cada
           número é a foto original)
  - Aumento de dados (AUMENTO_GALERIA em lbph_comum.h): cada foto gera
    também a versão espelhada e 4 versões deslocadas de 2 px. Isso
    deixou a galeria mais tolerante a pequenos erros de alinhamento
    e a luz vinda do outro lado.

Mudanças em relação à versão anterior:
  1. Pré-processamento Tan & Triggs (Gamma -> DoG -> máscara ->
     equalização de contraste -> tanh) no lugar da equalização de histograma.
  2. Máscara elíptica do rosto (sem cabelo/fundo/ombros).
  3. LTP (padrões superior e inferior) no lugar do LBP: 2 x 59 bins por célula.
  4. Células menores (grade 10x12 em vez de 5x6).
  5. Todo o pipeline vem de lbph_comum.h (idêntico no teste e na câmera).

Compilar:  gcc -O2 lbph_n.c -o lbph_n -ljpeg -lm
           (sem libjpeg: gcc -O2 -DLBPH_SEM_JPEG lbph_n.c -o lbph_n -lm)
Uso     :  ./lbph_n [lista.txt]
============================================================
*/
#include "lbph_comum.h"

int main(int argc, char **argv) {
    const char *caminhoLista = (argc > 1) ? argv[1] : "rostos/lista_imagens.txt";
    printf("Gerando assinaturas: %d celulas x %d bins = %d dimensoes | aumento = %d\n",
           NUM_BLOCOS, BINS_LBP, TAMANHO_VETOR_LBPH, AUMENTO_GALERIA);
    printf("TT=%d  MASCARA=%d  LTP=%d (t=%.2f)  grade=%dx%d\n", USAR_TT, USAR_MASCARA, USAR_LTP,
           (double)LTP_T, GRID_X, GRID_Y);

    inicializarLBPH();

    FILE *lista = fopen(caminhoLista, "r");
    if (!lista) { printf("Erro: '%s' nao encontrado!\n", caminhoLista); return 1; }
    FILE *csv = fopen("assinaturas_n.csv", "w");
    if (!csv) { printf("Erro ao criar 'assinaturas_n.csv'.\n"); fclose(lista); return 1; }

    fprintf(csv, "rotulo,foto");
    for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) fprintf(csv, ",bin%d", i);
    fprintf(csv, "\n");

    double *vetor = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    uint8_t *cs = (uint8_t *)malloc(NPIX), *ci = (uint8_t *)malloc(NPIX);
    if (!vetor || !cs || !ci) { printf("Erro de memoria.\n"); return 1; }

    char linha[512];
    int fotos = 0, falhas = 0, linhas = 0;

    while (fgets(linha, sizeof(linha), lista)) {
        linha[strcspn(linha, "\r\n")] = '\0';
        if (strlen(linha) < 4) continue;

        char rotulo[256];
        extrair_rotulo(linha, rotulo, sizeof(rotulo));

        int w, h;
        uint8_t *cinza = lerImagemCinza(linha, &w, &h);
        if (!cinza) { printf("FALHA ao ler: %s\n", linha); falhas++; continue; }

        uint8_t *rosto = cinza;
        if (w != LARGURA_ALVO || h != ALTURA_ALVO) {
            printf("Aviso: %s tem %dx%d; sera redimensionada para %dx%d.\n", linha, w, h, LARGURA_ALVO, ALTURA_ALVO);
            rosto = redimensionarBilinear(cinza, w, h, LARGURA_ALVO, ALTURA_ALVO);
            free(cinza);
            if (!rosto) { falhas++; continue; }
        }

        uint8_t *variantes[MAX_VARIANTES];
        int nv = gerarVariantes(rosto, variantes, AUMENTO_GALERIA);
        for (int v = 0; v < nv; v++) {
            rostoParaCodigos(variantes[v], cs, ci);
            histogramasLBPH(cs, ci, vetor);
            fprintf(csv, "%s,%d", rotulo, fotos);
            for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) fprintf(csv, ",%.5g", vetor[i]);
            fprintf(csv, "\n");
            free(variantes[v]);
            linhas++;
        }
        free(rosto);
        printf("OK [%s] foto %d: %s (%d linha(s))\n", rotulo, fotos, linha, nv);
        fotos++;
    }

    fclose(lista); fclose(csv);
    free(vetor); free(cs); free(ci);

    printf("\n==========================================\n");
    printf("Fotos processadas: %d | falhas: %d | linhas gravadas: %d\n", fotos, falhas, linhas);
    printf("Arquivo gerado: assinaturas_n.csv\n");
    printf("Proximo passo: ./reconhecimento_n --calibrar\n");
    printf("==========================================\n");
    return 0;
}