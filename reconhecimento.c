#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <jpeglib.h>

#define BLOCO 3
#define GRID_X 5
#define GRID_Y 5
#define NUM_BLOCOS (GRID_X * GRID_Y)
#define BINS_LBP 256
#define TAMANHO_VETOR_LBPH (NUM_BLOCOS * BINS_LBP)
#define MAX_PESSOAS 50

/* Estrutura para armazenar os perfis lidos do CSV e as suas respetivas distâncias */
typedef struct {
    char rotulo[256];
    double vetor[TAMANHO_VETOR_LBPH];
    double distancia;
} Perfil;

/* ============================================================
   FUNÇÕES AUXILIARES DO LBP
   ============================================================ */
int somaBloco(int *integral, int larguraIntegral, int x, int y, int tamanho) {
    int x1 = x; int y1 = y; int x2 = x + tamanho; int y2 = y + tamanho;
    return integral[y2 * larguraIntegral + x2] - integral[y1 * larguraIntegral + x2]
         - integral[y2 * larguraIntegral + x1] + integral[y1 * larguraIntegral + x1];
}

uint8_t *lerJPEG(const char *nomeArquivo, int *largura, int *altura) {
    FILE *arquivo = fopen(nomeArquivo, "rb");
    if (!arquivo) { printf("Erro ao abrir %s.\n", nomeArquivo); return NULL; }

    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, arquivo);
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);

    *largura = cinfo.output_width;
    *altura = cinfo.output_height;
    int canais = cinfo.output_components;

    uint8_t *imagem = malloc((*largura) * (*altura) * sizeof(uint8_t));
    while (cinfo.output_scanline < cinfo.output_height) {
        uint8_t *linha = malloc((*largura) * canais * sizeof(uint8_t));
        JSAMPROW linhaPointer = linha;
        jpeg_read_scanlines(&cinfo, &linhaPointer, 1);
        int y = cinfo.output_scanline - 1;
        for (int x = 0; x < *largura; x++) {
            uint8_t vermelho = linha[x * canais + 0];
            uint8_t verde    = linha[x * canais + 1];
            uint8_t azul     = linha[x * canais + 2];
            imagem[y * (*largura) + x] = (uint8_t)(0.299 * vermelho + 0.587 * verde + 0.114 * azul);
        }
        free(linha);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    fclose(arquivo);
    return imagem;
}

/* ============================================================
   HISTOGRAMA NORMALIZADO L1 POR BLOCO DA FOTO DE TESTE
   ============================================================ */
void calcularHistogramaLBPHNormalizado(uint8_t *imagemLBP, int largura, int altura, double *vetorLBPH) {
    for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) vetorLBPH[i] = 0.0;
    int larguraBloco = largura / GRID_X;
    int alturaBloco = altura / GRID_Y;

    for (int gy = 0; gy < GRID_Y; gy++) {
        for (int gx = 0; gx < GRID_X; gx++) {
            int offset = (gy * GRID_X + gx) * BINS_LBP;
            int xInicio = gx * larguraBloco;
            int xFim = (gx == GRID_X - 1) ? largura : (gx + 1) * larguraBloco;
            int yInicio = gy * alturaBloco;
            int yFim = (gy == GRID_Y - 1) ? altura : (gy + 1) * alturaBloco;

            int totalPixelsBloco = 0;

            // 1. Acumula frequências brutas
            for (int y = yInicio; y < yFim; y++) {
                for (int x = xInicio; x < xFim; x++) {
                    uint8_t codigoLBP = imagemLBP[y * largura + x];
                    vetorLBPH[offset + codigoLBP] += 1.0;
                    totalPixelsBloco++;
                }
            }

            // 2. Normaliza dividindo pelo total de pixels do bloco
            if (totalPixelsBloco > 0) {
                for (int bin = 0; bin < BINS_LBP; bin++) {
                    vetorLBPH[offset + bin] /= (double)totalPixelsBloco;
                }
            }
        }
    }
}

/* ============================================================
   FUNÇÃO DE DISTÂNCIA EUCLIDIANA PARA VETORES NORMALIZADOS (double)
   ============================================================ */
double calcularDistanciaEuclidiana(double *vetorNovaFoto, double *vetorCentroide, int tamanho) {
    double soma_quadrados = 0.0;
    for (int i = 0; i < tamanho; i++) {
        double diferenca = vetorNovaFoto[i] - vetorCentroide[i];
        soma_quadrados += (diferenca * diferenca);
    }
    return sqrt(soma_quadrados);
}

/* ============================================================
   FUNÇÃO DE COMPARAÇÃO PARA ORDENAR O RANKING (qsort)
   ============================================================ */
int compararDistancias(const void *a, const void *b) {
    Perfil *perfilA = (Perfil *)a;
    Perfil *perfilB = (Perfil *)b;
    if (perfilA->distancia < perfilB->distancia) return -1;
    if (perfilA->distancia > perfilB->distancia) return 1;
    return 0;
}

/* ============================================================
   MAIN
   ============================================================ */
int main() {
    // 1. DEFINA AQUI A NOVA FOTO QUE SERÁ TESTADA
    const char *novaFoto = "iara1_20260929_150937_061319.jpg";

    /* --- CARREGAR BASE DE DADOS NORMALIZADA (CENTROIDES) --- */
    FILE *ficheiro_bd = fopen("centroides.csv", "r");
    if (!ficheiro_bd) {
        printf("Erro: 'centroides.csv' não encontrado. Treine o modelo primeiro.\n");
        return 1;
    }

    Perfil perfis[MAX_PESSOAS];
    int total_perfis = 0;
    char *linha = malloc(65536 * sizeof(char));

    fgets(linha, 65536, ficheiro_bd); // Ignora cabeçalho
    while (fgets(linha, 65536, ficheiro_bd)) {
        linha[strcspn(linha, "\r\n")] = '\0';
        char *token = strtok(linha, ",");
        if (!token) continue;

        strcpy(perfis[total_perfis].rotulo, token);
        for (int j = 0; j < TAMANHO_VETOR_LBPH; j++) {
            token = strtok(NULL, ",");
            if (token) perfis[total_perfis].vetor[j] = atof(token);
        }
        total_perfis++;
    }
    fclose(ficheiro_bd);
    free(linha);

    /* --- EXTRAIR LBP E NORMALIZAR NOVA FOTO --- */
    printf("A processar nova foto: %s\n", novaFoto);
    int largura, altura;
    uint8_t *imagemOriginal = lerJPEG(novaFoto, &largura, &altura);
    if (!imagemOriginal) return 1;

    int *integral = calloc((largura + 1) * (altura + 1), sizeof(int));
    for (int y = 1; y <= altura; y++) {
        for (int x = 1; x <= largura; x++) {
            integral[y * (largura + 1) + x] = imagemOriginal[(y - 1) * largura + (x - 1)]
                + integral[(y - 1) * (largura + 1) + x] + integral[y * (largura + 1) + (x - 1)]
                - integral[(y - 1) * (largura + 1) + (x - 1)];
        }
    }

    int tamanhoRegiao = 3 * BLOCO;
    uint8_t *resultado = calloc(largura * altura, sizeof(uint8_t));
    int dx[8] = {0, 1, 2, 2, 2, 1, 0, 0}, dy[8] = {0, 0, 0, 1, 2, 2, 2, 1};

    for (int y = 0; y <= altura - tamanhoRegiao; y++) {
        for (int x = 0; x <= largura - tamanhoRegiao; x++) {
            int cx = x + BLOCO, cy = y + BLOCO;
            int somaCentro = somaBloco(integral, largura + 1, cx, cy, BLOCO);
            uint8_t codigo = 0;
            for (int i = 0; i < 8; i++) {
                if (somaBloco(integral, largura + 1, x + dx[i]*BLOCO, y + dy[i]*BLOCO, BLOCO) >= somaCentro) {
                    codigo |= (1 << i);
                }
            }
            resultado[(y + tamanhoRegiao/2) * largura + (x + tamanhoRegiao/2)] = codigo;
        }
    }

    // Vetor alocado como double para conter as probabilidades normalizadas
    double *vetorNovo = malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    calcularHistogramaLBPHNormalizado(resultado, largura, altura, vetorNovo);

    free(imagemOriginal); free(integral); free(resultado);

    /* --- CALCULAR DISTÂNCIAS E IDENTIFICAR --- */
    for (int i = 0; i < total_perfis; i++) {
        perfis[i].distancia = calcularDistanciaEuclidiana(vetorNovo, perfis[i].vetor, TAMANHO_VETOR_LBPH);
    }

    // Ordena os perfis do menor para o maior valor de distância (Menor distância = Mais parecido)
    qsort(perfis, total_perfis, sizeof(Perfil), compararDistancias);

    /* --- EXIBIR RESULTADOS --- */
    printf("\n==========================================\n");
    // Limiar ajustado para vetores com normalização L1 por bloco
    double LIMIAR_DE_ACEITACAO = 0.35; 

    if (perfis[0].distancia <= LIMIAR_DE_ACEITACAO) {
        printf(">> IDENTIFICADO COMO: %s <<\n", perfis[0].rotulo);
    } else {
        printf(">> ALERTA: PESSOA DESCONHECIDA! <<\n");
        printf("   (O mais parecido foi %s, mas com distancia %.4f, acima do limite %.2f)\n", 
               perfis[0].rotulo, perfis[0].distancia, LIMIAR_DE_ACEITACAO);
    }
    printf("------------------------------------------\n");
    printf("Relação de similaridade com a base de dados:\n");
    
    for (int i = 0; i < total_perfis; i++) {
        printf("%d. %-20s | Distancia: %.4f\n", i + 1, perfis[i].rotulo, perfis[i].distancia);
    }
    printf("==========================================\n");

    free(vetorNovo);
    return 0;
}